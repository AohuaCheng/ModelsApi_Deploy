#!/usr/bin/env python3
"""
修复 Hugging Face 缓存结构中的符号链接
用于修复因 exFAT 文件系统传输导致的符号链接丢失问题
"""
import os
import sys

# 设置 Hugging Face 镜像端点
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['HF_HUB_CACHE'] = '/data3/models'

from huggingface_hub import snapshot_download

def fix_cache_structure(repo_id, cache_dir, token=None):
    """
    修复缓存结构，只下载缺失的符号链接和元数据
    不会重新下载已存在的 blobs 文件
    """
    print(f"开始修复缓存结构: {repo_id}")
    print(f"缓存目录: {cache_dir}")
    print("注意：不会重新下载大文件，因为 blobs 已存在")
    print("-" * 60)
    
    try:
        # snapshot_download 会自动检测已存在的 blobs 并创建符号链接
        # local_files_only=False 允许下载缺失的元数据
        download_kwargs = {
            'repo_id': repo_id,
            'cache_dir': cache_dir,
            'local_files_only': False,  # 允许下载缺失的元数据
            # resume_download 参数已废弃，默认会自动恢复下载
        }
        
        # 如果提供了 token，添加到参数中
        if token:
            download_kwargs['token'] = token
        
        model_path = snapshot_download(**download_kwargs)
        print(f"\n✓ 缓存结构修复完成！")
        print(f"模型路径: {model_path}")
        return True
    except Exception as e:
        print(f"\n✗ 错误: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    repo_id = "Qwen/Qwen3-30B-A3B-Instruct-2507"
    cache_dir = "/data3/models"
    token = None
    
    if len(sys.argv) > 1:
        repo_id = sys.argv[1]
    if len(sys.argv) > 2:
        cache_dir = sys.argv[2]
    if len(sys.argv) > 3:
        token = sys.argv[3]
    
    # 如果提供了 token，设置环境变量
    if token:
        os.environ['HF_TOKEN'] = token
        print(f"已设置 Hugging Face token")
    
    success = fix_cache_structure(repo_id, cache_dir, token)
    sys.exit(0 if success else 1)

