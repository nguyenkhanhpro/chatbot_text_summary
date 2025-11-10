import torch

class Config:
    # Cấu hình model
    MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    
    # Cấu hình thiết bị
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    TORCH_DTYPE = torch.float16 if torch.cuda.is_available() else torch.float32
    
    # Tham số sinh văn bản
    DEFAULT_MAX_LENGTH = 200
    DEFAULT_TEMPERATURE = 0.7
    DEFAULT_TOP_P = 0.9
    DEFAULT_TOP_K = 50
    DEFAULT_REPETITION_PENALTY = 1.2
    
    # Cấu hình Gradio
    GRADIO_SHARE = True
    GRADIO_SERVER_PORT = 7860
    
    # Prompt template tiếng Việt
    SYSTEM_PROMPT = '''Bạn là trợ lý AI chuyên nghiệp trong việc tóm tắt văn bản.
Nhiệm vụ của bạn là đọc và hiểu văn bản, sau đó tạo ra bản tóm tắt ngắn gọn, súc tích bằng TIẾNG VIỆT.
Bản tóm tắt phải:
- Giữ được các ý chính quan trọng nhất
- Ngắn gọn và dễ hiểu
- Viết hoàn toàn bằng tiếng Việt
- Không bỏ sót thông tin quan trọng'''
