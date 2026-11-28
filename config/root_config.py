# -----------------
# DATASET ROOTS
# -----------------
import os

# protocol dataset note :
# TrainData is pretrained data,
# TestData1~3 are different tasks data,
# TestData is test data

# -------------
# TrainData 预训练数据集
# TestData1~3 CL中不同任务的数据集
# TestData 预训练和 CL的测试数据集
# ---------------

# protocol dataset path
protocol_path = os.environ.get('PROTOCOL_DATASET_PATH', '/root/autodl-tmp/Protocol_DataSet')  # 协议数据路径

# RML dataset path
RML_path = '/root/autodl-tmp/datasets/RML'  # RML数据路径

# 当每个 RML 数据集位于不同目录时，使用以下映射
RML_DATASET_PATHS = {
    '2016.10a': os.environ.get('RML2016A_PATH', '/root/autodl-tmp/RML2016.10a'),
    '2016.10b': os.environ.get('RML2016B_PATH', '/root/autodl-tmp/RML2016.10b'),
    '2018.01a': os.environ.get('RML2018A_PATH', '/root/autodl-tmp/RML2018.01a'),
    'RML22':    os.environ.get('RML2022_PATH', '/root/autodl-tmp/RML2022'),
}

# -----------------
# OTHER PATHS
# -----------------
# save pretrained model and logs
pretrain_path = './pretrained'  # 保存预训练模型和日志的路径
# All logs and checkpoints will be saved here
exp_root = './results'  # 保存 CL中不同任务的结果
# the path to save t-SNE visual pictures
tsne_path = './results/tsne'  # t-SNE可视化图


# import os
# if os.path.exists(protocol_path):
#     print("protocol path exists")
# if os.path.exists(RML_path):
#     print("RML path exists")

