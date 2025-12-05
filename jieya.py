
import zipfile
import os
 
# 指定zip文件的路径
zip_file_path = 'ultralytics-main.zip'  # 替换为你的zip文件的实际路径
 
# 指定解压目录（可选，默认为当前工作目录）
extract_dir = './'  # 如果需要指定解压目录，请替换为实际路径
if not os.path.exists(extract_dir):
    os.makedirs(extract_dir)  # 如果目录不存在，则创建
 
# 打开zip文件并解压
with zipfile.ZipFile(zip_file_path, 'r') as zip_ref:
    zip_ref.extractall(extract_dir if extract_dir else os.getcwd())
