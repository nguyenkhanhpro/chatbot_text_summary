# Text Summary Chatbot 

**A lightweight text summarization chatbot using TinyLlama-1.1B-Chat-v1.0 from Hugging Face.**

---

## Tiếng Việt

### Giới thiệu
Dự án **Text Summary Chatbot** là một trợ lý tóm tắt văn bản thông minh, được xây dựng bằng Python và sử dụng mô hình ngôn ngữ nhỏ **TinyLlama-1.1B-Chat-v1.0** từ Hugging Face Transformers.

> **Lưu ý**: Mô hình hiện tại hoạt động tốt với tiếng Anh. Tóm tắt tiếng Việt **chưa tối ưu** do mô hình chưa được huấn luyện chuyên sâu trên dữ liệu tiếng Việt. Chúng tôi đang cải thiện điều này trong các phiên bản tiếp theo.

### Tính năng
- Tóm tắt văn bản tiếng Anh hiệu quả
- Giao diện chat đơn giản
- Chạy cục bộ, nhẹ (chỉ ~1.1B tham số)
- Dễ mở rộng và tùy chỉnh

### Công nghệ
- **Model**: `TinyLlama/TinyLlama-1.1B-Chat-v1.0`
- **Framework**: Hugging Face Transformers, Gradio
- **Ngôn ngữ**: Python

---

## English

### Introduction
**Text Summary Chatbot** is a lightweight, intelligent text summarization assistant built with Python and powered by the **TinyLlama-1.1B-Chat-v1.0** model from Hugging Face Transformers.

> **Note**: The model performs well on English. **Vietnamese summarization is not yet accurate** due to limited pretraining on Vietnamese data. We are working on improving this in future versions.

### Features
- Effective English text summarization
- Simple chat interface
- Runs locally, lightweight (~1.1B parameters)
- Easy to extend and customize

### Tech Stack
- **Model**: `TinyLlama/TinyLlama-1.1B-Chat-v1.0`
- **Framework**: Hugging Face Transformers, Gradio
- **Language**: Python

---

## How to Run

```bash
# 1. Clone repository
git clone https://github.com/nguyenkhanhpro/chatbot_text_summary.git
cd chatbot_text_summary

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app
python summarizer.py
```