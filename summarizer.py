import torch
from config import Config

class TextSummarizer:
    '''Lớp xử lý tóm tắt văn bản'''
    
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self.config = Config()
    
    def create_prompt(self, text):
        '''Tạo prompt tiếng Việt theo format chat của TinyLlama'''
        prompt = f'''<|system|>
{self.config.SYSTEM_PROMPT}</s>
<|user|>
Hãy tóm tắt văn bản sau đây bằng tiếng Việt. Chỉ viết bản tóm tắt, không giải thích thêm:

{text}</s>
<|assistant|>
Tóm tắt: '''
        return prompt
    
    def summarize(self, text, max_length=None, temperature=None):
        '''
        Tóm tắt văn bản bằng tiếng Việt
        
        Args:
            text (str): Văn bản cần tóm tắt
            max_length (int): Độ dài tối đa của bản tóm tắt (số tokens)
            temperature (float): Độ sáng tạo (0.1-1.0, thấp = chính xác, cao = đa dạng)
        
        Returns:
            str: Bản tóm tắt
        '''
        # Kiểm tra input
        if not text or not text.strip():
            return "[LỖI] Vui lòng nhập văn bản cần tóm tắt."
        
        # Kiểm tra độ dài tối thiểu
        if len(text.split()) < 20:
            return "[LỖI] Văn bản quá ngắn. Vui lòng nhập văn bản dài hơn (ít nhất 20 từ)."
        
        # Sử dụng giá trị mặc định nếu không được cung cấp
        if max_length is None:
            max_length = self.config.DEFAULT_MAX_LENGTH
        if temperature is None:
            temperature = self.config.DEFAULT_TEMPERATURE
        
        try:
            # Tạo prompt
            prompt = self.create_prompt(text)
            
            # Tokenize
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
            
            # Tính số tokens của input
            input_length = inputs.input_ids.shape[1]
            
            # Generate
            print(f"Đang tóm tắt văn bản ({len(text.split())} từ)...")
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=int(max_length),
                    temperature=float(temperature),
                    do_sample=True,
                    top_p=self.config.DEFAULT_TOP_P,
                    top_k=self.config.DEFAULT_TOP_K,
                    repetition_penalty=self.config.DEFAULT_REPETITION_PENALTY,
                    pad_token_id=self.tokenizer.eos_token_id,
                    eos_token_id=self.tokenizer.eos_token_id
                )
            
            # Decode
            full_response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # Trích xuất phần tóm tắt
            if "Tóm tắt: " in full_response:
                summary = full_response.split("Tóm tắt: ")[-1].strip()
            elif "<|assistant|>" in full_response:
                summary = full_response.split("<|assistant|>")[-1].strip()
                if summary.startswith("Tóm tắt: "):
                    summary = summary[9:].strip()
            else:
                summary = full_response[len(prompt):].strip()
            
            # Làm sạch output
            summary = summary.replace("</s>", "").strip()
            
            print(f"Tóm tắt hoàn thành!")
            return summary
            
        except Exception as e:
            error_msg = f"[LỖI] Lỗi khi tóm tắt: {str(e)}"
            print(error_msg)
            return error_msg
    
    def get_statistics(self, original_text, summary):
        '''Lấy thống kê so sánh văn bản gốc và bản tóm tắt'''
        original_words = len(original_text.split())
        summary_words = len(summary.split())
        compression_ratio = (1 - summary_words / original_words) * 100 if original_words > 0 else 0
        
        stats = f'''Thống kê:
- Văn bản gốc: {original_words} từ
- Bản tóm tắt: {summary_words} từ
- Tỷ lệ nén: {compression_ratio:.1f}%'''
        
        return stats