import requests

# 测试后端 API
print("测试音频分析 API...")

# 健康检查
try:
    response = requests.get("http://localhost:8000/health")
    print(f"健康检查：{response.json()}")
except Exception as e:
    print(f"健康检查失败：{e}")

# 测试分析接口（需要一个测试音频文件）
print("\n请上传一个测试音频文件到 http://localhost:8000/docs 进行测试")
print("\nAPI 文档地址：http://localhost:8000/docs")
