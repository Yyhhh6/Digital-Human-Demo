# Digital Human Demo

一个基于 **Ovi** 和 **Qwen3.0-Omni** 的数字人项目。

## 项目简介

这是一个融合先进 AI 模型的数字人演示项目，结合 Ovi 的视觉能力和 Qwen3.0-Omni 的多模态理解，为用户呈现交互式的数字人体验。

## 技术栈

- **Ovi**: 视觉处理和数字人生成引擎
- **Qwen3.0-Omni**: 多模态大语言模型，支持文本、语音、图像等多种输入

## 项目结构

```
Digital-Human-Demo/
├── README.md           # 项目文档
├── notebooks/          # Jupyter Notebook 文件
├── src/                # 源代码
├── models/             # 模型文件
└── config/             # 配置文件
```

## 快速开始

### 前置要求

- Python 3.8+
- Jupyter Notebook
- 必要的依赖包（见 requirements.txt）

### 安装

```bash
# 克隆仓库
git clone https://github.com/Yyhhh6/Digital-Human-Demo.git
cd Digital-Human-Demo

# 安装依赖
pip install -r requirements.txt
```

### 使用

1. **打开 Jupyter Notebook**
   ```bash
   jupyter notebook
   ```

2. **运行演示脚本**
   - 选择 notebooks 目录中的 `.ipynb` 文件
   - 按照说明逐步执行单元格

## 主要功能

- 🎭 **数字人生成**: 使用 Ovi 生成逼真的数字人形象
- 💬 **多模态交互**: 支持文本、语音、图像等多种输入方式
- 🎯 **智能对话**: 基于 Qwen3.0-Omni 的自然语言理解和生成
- 🔧 **灵活配置**: 可定制的参数和模型设置

## 使用示例

```python
# 示例代码（具体实现请参考项目文件）
from digital_human import DigitalHuman

# 初始化数字人
human = DigitalHuman(model='qwen3.0-omni')

# 与数字人交互
response = human.chat("你好，今天天气如何？")
print(response)
```

## 配置说明

在项目根目录的配置文件中调整以下参数：

- `model_path`: 模型文件路径
- `voice_enabled`: 是否启用语音输出
- `response_style`: 数字人的回答风格
- `generation_params`: 生成参数配置

## 常见问题

**Q: 项目运行需要 GPU 吗？**  
A: 推荐使用 GPU 以获得更好的性能，但 CPU 也可以运行。

**Q: 如何替换为自己的模型？**  
A: 修改配置文件中的 `model_path`，确保模型格式兼容。

## 贡献指南

欢迎提交 Issue 和 Pull Request！

## 许可证

[选择合适的许可证，如 MIT、Apache 2.0 等]

## 联系方式

- GitHub: [@Yyhhh6](https://github.com/Yyhhh6)
- Issues: [提交问题](https://github.com/Yyhhh6/Digital-Human-Demo/issues)

---

**更新时间**: 2026 年 6 月  
**最后修改**: [自动生成]
