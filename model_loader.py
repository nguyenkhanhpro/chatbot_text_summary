
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from config import Config

class ModelLoader:
    '''Lớp quản lý việc tải và xử lý model'''
    
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.config = Config()
    
    def load_model(self):
        '''Tải model và tokenizer từ Hugging Face'''
        print(f"Đang tải model {self.config.MODEL_NAME}...")
        print(f"Thiết bị: {self.config.DEVICE}")
        
        try:
            # Tải tokenizer
            print("Đang tải tokenizer...")
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.config.MODEL_NAME,
                trust_remote_code=True
            )
            
            # Tải model
            print("Đang tải model (có thể mất vài phút)...")
            self.model = AutoModelForCausalLM.from_pretrained(
                self.config.MODEL_NAME,
                torch_dtype=self.config.TORCH_DTYPE,
                device_map="auto",
                trust_remote_code=True
            )
            
            print(f"Model đã được tải thành công!")
            print(f"Đang chạy trên: {self.model.device}")
            print("=" * 60)
            
            return self.model, self.tokenizer
            
        except Exception as e:
            print(f"[LỖI] Lỗi khi tải model: {str(e)}")
            raise e
    
    def get_model_info(self):
        '''Lấy thông tin chi tiết về model'''
        if self.model is None:
            return "Model chưa được tải"
        
        num_params = sum(p.numel() for p in self.model.parameters())
        num_params_trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        info = {
            "Tên model": self.config.MODEL_NAME,
            "Thiết bị": str(self.model.device),
            "Kiểu dữ liệu": str(self.config.TORCH_DTYPE),
            "Tổng số tham số": f"{num_params:,}",
            "Số tham số trainable": f"{num_params_trainable:,}",
            "Kích thước (ước tính)": f"{num_params * 2 / 1e9:.2f} GB"
        }
        
        return info
