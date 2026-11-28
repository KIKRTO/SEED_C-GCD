import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm


def calculate_density_batch(features, K, K_d, batch_size=256):
    """
    Calculate density for each sample based on K-nearest neighbors

    Args:
        features: [N, D] feature tensor
        K: number of nearest neighbors
        batch_size: batch size for computation

    Returns:
        densities: [N] density values
        knn_indices: [N, K] indices of K nearest neighbors
    """
    num_samples = features.shape[0]
    all_densities = []
    all_knn_indices = []
    features_norm = F.normalize(features, dim=-1)

    for i in tqdm(range(0, num_samples, batch_size), desc="Calculating densities"):

        # Compute cosine similarity matrix
        # batch_features: [batch_size, D], features: [N, D]
        end = min(i + batch_size, num_samples)
        batch_features_norm = features_norm[i:end, :]
        sim_matrix = torch.matmul(batch_features_norm, features_norm.T)  # [batch_size, N]

        # Get K+1 nearest neighbors (including itself)
        similarities, indices = torch.sort(sim_matrix, descending=True, dim=1)
        # knn_indices = indices[:, :K + 1]
        # knn_similarities = similarities[:, :K + 1]

        # Average similarity excluding itself
        # avg_density = knn_similarities[:, 1:].mean(dim=1)

        # all_densities.append(avg_density.cpu())
        # all_knn_indices.append(knn_indices[:, 1:].cpu())

        # Average similarity excluding itself
        avg_density = similarities[:, 1:K + 1].mean(dim=1)
        all_densities.append(avg_density.cpu())

        all_knn_indices.append(indices[:, 1:K_d + 1].cpu())

    densities = torch.cat(all_densities)
    knn_indices = torch.cat(all_knn_indices)

    return densities, knn_indices


def find_density_peaks(knn_indices, densities, K):
    """
    Find density peaks - points whose density is higher than all their K-nearest neighbors

    Args:
        knn_indices: [N, K_d] indices of K_d nearest neighbors
        densities: [N] density values

    Returns:
        density_peaks: list of indices of density peaks
    """

    knn_indices = knn_indices[:, :K]

    density_peaks = []
    for i, knn in enumerate(knn_indices):
        if all(densities[i] > densities[knn]):
            density_peaks.append(i)
    return density_peaks


def nms_density_peaks(density_peaks, knn_indices, densities, iou_threshold=0.5):
    """
    Non-Maximum Suppression for density peaks based on IoU of neighbor sets

    Args:
        density_peaks: list of peak indices
        knn_indices: [N, K_d] indices of K_d nearest neighbors
        densities: [N] density values
        iou_threshold: IoU threshold for suppression

    Returns:
        filtered_peaks: list of filtered peak indices
    """
    if len(density_peaks) == 0:
        return []

    # Sort peaks by density (descending)
    sorted_peaks = sorted(density_peaks, key=lambda x: densities[x].item(), reverse=True)

    filtered_peaks = []
    suppressed = set()

    for i, peak_i in enumerate(sorted_peaks):
        if peak_i in suppressed:
            continue

        filtered_peaks.append(peak_i)
        neighbors_i = set(knn_indices[peak_i].tolist())

        for j in range(i + 1, len(sorted_peaks)):
            peak_j = sorted_peaks[j]
            if peak_j in suppressed:
                continue

            neighbors_j = set(knn_indices[peak_j].tolist())

            # Calculate IoU
            intersection = len(neighbors_i & neighbors_j)
            union = len(neighbors_i | neighbors_j)
            iou = intersection / union if union > 0 else 0
            # print(f"{i}-{j} | intersection:{intersection} | union:{union} | iou: {iou}:")

            if iou > iou_threshold:
                suppressed.add(peak_j)

    return filtered_peaks


def soft_nearest_neighbor_classifier(features, support_features, support_labels, tau=0.1):
    """
    Soft Nearest Neighbor classifier

    Args:
        features: [batch_size, D] query features
        support_features: [num_support, D] support set features
        support_labels: [num_support, num_classes] one-hot labels
        tau: temperature parameter

    Returns:
        predictions: [batch_size, num_classes] probability distribution
    """
    # Normalize features
    features = F.normalize(features, dim=-1)
    support_features = F.normalize(support_features, dim=-1)

    # Compute similarities
    similarities = torch.matmul(features, support_features.T) / tau  # [batch_size, num_support]

    # Softmax over support set
    exp_sim = torch.exp(similarities)
    weights = exp_sim / exp_sim.sum(dim=-1, keepdim=True)

    # Weighted average of labels
    predictions = torch.matmul(weights, support_labels)
    # print("predictions:", predictions.shape)
    # print("predictions:", predictions)

    return predictions


def cosine_sim(peak_features, memory_features, batch_size=256, device=None):
    peak_features = F.normalize(peak_features, dim=-1).to(device)
    memory_features = F.normalize(memory_features, dim=-1).to(device)

    similarities = []

    for i in range(0, peak_features.shape[0], batch_size):
        end = min(i + batch_size, peak_features.shape[0])
        similarities.append(torch.matmul(peak_features[i : end], memory_features.T))

    similarities = torch.cat(similarities, dim=0)

    return similarities