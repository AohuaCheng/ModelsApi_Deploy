#!/usr/bin/env python3
"""
修复 AWQ Llama 模型的 Hugging Face 缓存结构
将直接放在 models--xxx 目录下的文件移动到正确的 snapshots/<hash>/ 结构中
"""
import os
import sys
import shutil
import hashlib
import json
from pathlib import Path

def get_repo_hash(repo_id):
    """生成一个简单的 hash 作为 snapshot 目录名"""
    return hashlib.md5(repo_id.encode()).hexdigest()[:8]

def fix_cache_structure(model_dir, repo_id):
    """
    修复缓存结构：
    1. 创建 snapshots/<hash>/ 目录
    2. 移动文件到 snapshots/<hash>/
    3. 创建 refs/main 指向该 hash
    """
    model_dir = Path(model_dir)
    if not model_dir.exists():
        print(f"错误: 目录不存在: {model_dir}")
        return False
    
    # 检查是否已经有 snapshots 目录
    snapshots_dir = model_dir / "snapshots"
    snapshot_path = None
    
    if snapshots_dir.exists():
        print(f"snapshots 目录已存在，检查内容...")
        existing_snapshots = list(snapshots_dir.iterdir())
        if existing_snapshots:
            snapshot_path = snapshots_dir / existing_snapshots[0].name
            print(f"找到现有 snapshot: {snapshot_path.name}")
            # 检查 snapshot 目录中是否有 model-*.safetensors 文件
            safetensors_in_snapshot = list(snapshot_path.glob("model-*.safetensors"))
            if safetensors_in_snapshot:
                print(f"✓ snapshot 目录中已有 {len(safetensors_in_snapshot)} 个 model 文件，结构正确")
                return True
            else:
                print(f"⚠ snapshot 目录中缺少 model 文件，需要移动")
        else:
            # snapshots 目录存在但为空，创建新的 snapshot
            snapshot_hash = get_repo_hash(repo_id)
            snapshot_path = snapshots_dir / snapshot_hash
            snapshot_path.mkdir(exist_ok=True)
            print(f"创建新的 snapshot 目录: {snapshot_path}")
    else:
        # 创建 snapshots 目录
        snapshots_dir.mkdir(exist_ok=True)
        snapshot_hash = get_repo_hash(repo_id)
        snapshot_path = snapshots_dir / snapshot_hash
        snapshot_path.mkdir(exist_ok=True)
        print(f"创建 snapshot 目录: {snapshot_path}")
    
    # 移动文件到 snapshots/<hash>/
    files_to_move = [
        "config.json",
        "generation_config.json",
        "model.safetensors.index.json",
        "special_tokens_map.json",
        "tokenizer_config.json",
        "README.md",
        ".gitattributes",
    ]
    
    # 移动所有 model-*.safetensors 文件
    safetensors_files = list(model_dir.glob("model-*.safetensors"))
    
    moved_count = 0
    for item in model_dir.iterdir():
        if item.is_file():
            if item.name in files_to_move or item.name.startswith("model-"):
                dest = snapshot_path / item.name
                if not dest.exists():
                    print(f"移动: {item.name} -> {snapshot_path.name}/")
                    shutil.move(str(item), str(dest))
                    moved_count += 1
                else:
                    print(f"跳过（已存在）: {item.name}")
    
    # 移动 .cache 目录（如果有）
    cache_dir = model_dir / ".cache"
    if cache_dir.exists():
        dest_cache = snapshot_path / ".cache"
        if not dest_cache.exists():
            print(f"移动: .cache/ -> {snapshot_path.name}/")
            shutil.move(str(cache_dir), str(dest_cache))
    
    # 创建 refs/main 指向该 snapshot
    refs_dir = model_dir / "refs"
    refs_dir.mkdir(exist_ok=True)
    main_ref = refs_dir / "main"
    if not main_ref.exists():
        main_ref.write_text(snapshot_hash)
        print(f"创建 refs/main -> {snapshot_hash}")
    
    print(f"\n✓ 修复完成！移动了 {moved_count} 个文件")
    print(f"Snapshot 路径: {snapshot_path}")
    return True

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("用法: python3 fix_awq_cache.py <model_dir> <repo_id>")
        print("\n示例:")
        print("  python3 fix_awq_cache.py /data3/models/models--kosbu--Llama-3.3-70B-Instruct-AWQ kosbu/Llama-3.3-70B-Instruct-AWQ")
        sys.exit(1)
    
    model_dir = sys.argv[1]
    repo_id = sys.argv[2]
    
    success = fix_cache_structure(model_dir, repo_id)
    sys.exit(0 if success else 1)
