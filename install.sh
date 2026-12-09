#!/bin/bash
set -e

cd "$(dirname "$0")"

echo "检查 Python..."
if command -v python3.13 >/dev/null 2>&1; then
    PYTHON=python3.13
elif command -v python3 >/dev/null 2>&1; then
    PYTHON=python3
else
    echo "错误：未找到 Python，请先安装 Python 3。"
    exit 1
fi

echo "使用：$($PYTHON --version)"

if [ ! -d venv ]; then
    "$PYTHON" -m venv venv
fi

./venv/bin/python -m pip install --upgrade pip
./venv/bin/python -m pip install -r requirements.txt

if [ ! -f .env ]; then
    echo "提示：请创建 .env 文件并填写邮件配置。"
fi

./venv/bin/python -m py_compile stock_screener.py

echo "安装完成。"
echo "请确认 .env 配置后，再手动运行程序。"
