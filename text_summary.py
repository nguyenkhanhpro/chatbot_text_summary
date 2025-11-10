import gradio as gr
from model_loader import ModelLoader
from summarizer import TextSummarizer
from config import Config

class SummarizationApp:
    '''Ứng dụng tóm tắt văn bản'''
    
    def __init__(self):
        self.config = Config()
        print("=" * 60)
        print("KHỞI ĐỘNG ỨNG DỤNG TÓM TẮT VĂN BẢN")
        print("=" * 60)
        
        # Tải model
        self.model_loader = ModelLoader()
        self.model, self.tokenizer = self.model_loader.load_model()
        
        # Khởi tạo summarizer
        self.summarizer = TextSummarizer(self.model, self.tokenizer)
        
        print("Ứng dụng sẵn sàng!")
        print("=" * 60)
    
    def summarize_interface(self, text, max_length, temperature):
        '''Giao diện tóm tắt cho Gradio'''
        if not text.strip():
            return "[LỖI] Vui lòng nhập văn bản cần tóm tắt.", ""
        
        # Tóm tắt
        summary = self.summarizer.summarize(text, max_length, temperature)
        
        # Lấy thống kê
        if not summary.startswith("[LỖI]"):
            stats = self.summarizer.get_statistics(text, summary)
        else:
            stats = ""
        
        return summary, stats
    
    def get_model_info_interface(self):
        '''Hiển thị thông tin model'''
        info = self.model_loader.get_model_info()
        info_text = ""
        for key, value in info.items():
            info_text += f"**{key}:** {value}\\n"
        return info_text
    
    def create_interface(self):
        '''Tạo giao diện Gradio'''
        
        # Custom CSS
        custom_css = """
        .main-header {
            text-align: center;
            color: #2563eb;
        }
        .footer {
            text-align: center;
            margin-top: 20px;
            color: #666;
        }
        """
        
        with gr.Blocks(theme=gr.themes.Soft(), css=custom_css, title="Tóm Tắt Văn Bản AI") as demo:
            
            # Header
            gr.Markdown(
                """
                # Ứng Dụng Tóm Tắt Văn Bản Thông Minh
                ### Sử dụng TinyLlama AI Model
                ---
                """
            )
            
            with gr.Tab("Tóm Tắt Văn Bản"):
                gr.Markdown("### Nhập văn bản cần tóm tắt và nhận kết quả ngay lập tức")
                
                with gr.Row():
                    with gr.Column(scale=1):
                        input_text = gr.Textbox(
                            label=" Văn bản gốc",
                            placeholder="Nhập hoặc dán văn bản dài vào đây...\\n\\nVí dụ: Bài báo, đoạn văn, tin tức, báo cáo...",
                            lines=15,
                            max_lines=20
                        )
                        
                        with gr.Row():
                            max_length_slider = gr.Slider(
                                minimum=50,
                                maximum=400,
                                value=self.config.DEFAULT_MAX_LENGTH,
                                step=10,
                                label=" Độ dài tóm tắt tối đa (tokens)",
                                info="Số lượng từ tối đa cho bản tóm tắt"
                            )
                        
                        with gr.Row():
                            temperature_slider = gr.Slider(
                                minimum=0.1,
                                maximum=1.0,
                                value=self.config.DEFAULT_TEMPERATURE,
                                step=0.05,
                                label=" Độ sáng tạo (Temperature)",
                                info="Thấp = chính xác hơn, Cao = đa dạng hơn"
                            )
                        
                        summarize_btn = gr.Button(
                            "Tóm Tắt Ngay",
                            variant="primary",
                            size="lg"
                        )
                        
                        clear_btn = gr.Button(" Xóa", variant="secondary")
                    
                    with gr.Column(scale=1):
                        output_text = gr.Textbox(
                            label=" Bản tóm tắt",
                            lines=15,
                            max_lines=20,
                            placeholder="Bản tóm tắt sẽ xuất hiện ở đây..."
                        )
                        
                        stats_output = gr.Markdown(
                            label="Thống kê",
                            value=""
                        )
                
                # Ví dụ mẫu
                gr.Markdown("### Ví dụ mẫu")
                gr.Examples(
                    examples=[
                        [
                            '''Trí tuệ nhân tạo (AI) là một lĩnh vực của khoa học máy tính tập trung vào việc tạo ra các hệ thống có khả năng thực hiện các nhiệm vụ thường đòi hỏi trí thông minh của con người. Những nhiệm vụ này bao gồm học hỏi, lập luận, giải quyết vấn đề, nhận thức và hiểu ngôn ngữ tự nhiên. AI đã có những bước tiến đáng kể trong những năm gần đây nhờ vào sự phát triển của machine learning và deep learning. Các ứng dụng của AI hiện nay rất đa dạng, từ trợ lý ảo, xe tự lái, hệ thống khuyến nghị, đến chẩn đoán y tế và nhiều lĩnh vực khác. Tuy nhiên, sự phát triển của AI cũng đặt ra nhiều thách thức về đạo đức, quyền riêng tư và tác động đến xã hội.''',
                            200,
                            0.7
                        ],
                        [
                            '''Biến đổi khí hậu là một trong những thách thức lớn nhất mà nhân loại đang phải đối mặt. Nhiệt độ trung bình toàn cầu đã tăng khoảng 1 độ C so với thời kỳ tiền công nghiệp, chủ yếu do hoạt động của con người như đốt nhiên liệu hóa thạch, phá rừng và các hoạt động công nghiệp khác. Hậu quả của biến đổi khí hậu bao gồm băng tan ở hai cực, mực nước biển dâng, thời tiết cực đoan ngày càng gia tăng, và ảnh hưởng nghiêm trọng đến hệ sinh thái và đa dạng sinh học. Để giải quyết vấn đề này, cộng đồng quốc tế đã cam kết giảm phát thải khí nhà kính, chuyển đổi sang năng lượng tái tạo và thực hiện các biện pháp thích ứng với biến đổi khí hậu.''',
                            200,
                            0.7
                        ],
                        [
                            '''Blockchain là công nghệ cơ sở dữ liệu phân tán được thiết kế để lưu trữ thông tin một cách an toàn và minh bạch. Mỗi khối trong chuỗi chứa dữ liệu giao dịch và được liên kết với khối trước đó thông qua mã hóa mật mã. Điều này tạo ra một chuỗi không thể thay đổi, khiến blockchain trở thành công nghệ lý tưởng cho các ứng dụng yêu cầu tính minh bạch và bảo mật cao. Bitcoin là ứng dụng blockchain nổi tiếng nhất, nhưng công nghệ này còn được áp dụng trong nhiều lĩnh vực khác như quản lý chuỗi cung ứng, hợp đồng thông minh, bầu cử điện tử và y tế.''',
                            150,
                            0.6
                        ]
                    ],
                    inputs=[input_text, max_length_slider, temperature_slider],
                    label=None
                )
                
                # Kết nối các nút
                summarize_btn.click(
                    fn=self.summarize_interface,
                    inputs=[input_text, max_length_slider, temperature_slider],
                    outputs=[output_text, stats_output]
                )
                
                clear_btn.click(
                    fn=lambda: ("", "", ""),
                    outputs=[input_text, output_text, stats_output]
                )
            
            with gr.Tab("Thông Tin Model"):
                gr.Markdown("### Chi tiết về Model AI")
                model_info = gr.Markdown(
                    value=self.get_model_info_interface()
                )
                
                refresh_btn = gr.Button("Làm mới thông tin")
                refresh_btn.click(
                    fn=self.get_model_info_interface,
                    outputs=model_info
                )
                
                gr.Markdown(
                    """
                    ---
                    ### Hướng dẫn sử dụng
                    
                    1. **Nhập văn bản**: Dán hoặc gõ văn bản cần tóm tắt vào ô bên trái
                    2. **Điều chỉnh tham số** (tùy chọn):
                       - Độ dài: Số lượng từ tối đa cho bản tóm tắt
                       - Temperature: Độ sáng tạo của AI (0.1-1.0)
                    3. **Nhấn "Tóm Tắt Ngay"**: Chờ vài giây để nhận kết quả
                    4. **Xem kết quả**: Bản tóm tắt xuất hiện ở ô bên phải
                    
                    ### Mẹo để có kết quả tốt:
                    - Văn bản nên có ít nhất 50-100 từ
                    - Văn bản rõ ràng, có cấu trúc tốt sẽ cho kết quả tốt hơn
                    - Với văn bản dài, tăng "Độ dài tóm tắt"
                    - Temperature 0.5-0.7 thường cho kết quả cân bằng nhất
                    """
                )
            
            with gr.Tab("Câu Hỏi Thường Gặp"):
                gr.Markdown(
                    """
                    ### Câu hỏi thường gặp
                    
                    **Q: Model này hoạt động như thế nào?**  
                    A: Ứng dụng sử dụng TinyLlama-1.1B, một mô hình ngôn ngữ AI được huấn luyện trên hàng tỷ từ. Model đọc hiểu văn bản và tạo ra bản tóm tắt ngắn gọn.
                    
                    **Q: Tôi có thể tóm tắt văn bản bao nhiêu từ?**  
                    A: Bạn có thể tóm tắt văn bản từ vài chục đến vài nghìn từ. Tuy nhiên, văn bản quá dài có thể mất nhiều thời gian xử lý.
                    
                    **Q: Kết quả có chính xác 100% không?**  
                    A: AI cố gắng tóm tắt chính xác nhất có thể, nhưng bạn nên kiểm tra lại nội dung quan trọng. Đây là công cụ hỗ trợ, không thay thế hoàn toàn con người.
                    
                    **Q: Tôi có thể tóm tắt văn bản tiếng Anh không?**  
                    A: Có, model có thể xử lý cả tiếng Việt và tiếng Anh, nhưng kết quả tiếng Việt có thể tốt hơn do cách thiết kế prompt.
                    
                    **Q: Dữ liệu của tôi có được lưu trữ không?**  
                    A: Không, mọi xử lý diễn ra local trên máy. Dữ liệu không được lưu trữ hay gửi đi đâu.
                    
                    **Q: Tại sao có lúc kết quả không như mong đợi?**  
                    A: TinyLlama là model nhỏ gọn (1.1B parameters) nên có thể không tốt bằng các model lớn hơn. Thử điều chỉnh temperature hoặc độ dài tóm tắt.
                    """
                )
            
            # Footer
            gr.Markdown(
                """
                ---
                <div class="footer">
                    <p>Phát triển bởi TinyLlama AI | Liên hệ hỗ trợ | <a href="https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0" target="_blank">Model Info</a></p>
                    <p>Powered by Gradio & Transformers</p>
                </div>
                """
            )
        
        return demo
    
    def launch(self):
        '''Khởi chạy ứng dụng'''
        demo = self.create_interface()
        print("\\n Đang khởi động web server...")
        print(f" Port: {self.config.GRADIO_SERVER_PORT}")
        print(f"Share: {'Có' if self.config.GRADIO_SHARE else 'Không'}\\n")
        
        demo.launch(
            share=self.config.GRADIO_SHARE,
            server_port=self.config.GRADIO_SERVER_PORT,

        )

def main():
    '''Hàm chính'''
    try:
        app = SummarizationApp()
        app.launch()
    except KeyboardInterrupt:
        print("\\n\\n Đã dừng ứng dụng. Tạm biệt!")
    except Exception as e:
        print(f"\\nLỗi nghiêm trọng: {str(e)}")
        print("Vui lòng kiểm tra lại cài đặt và thử lại.")

if __name__ == "__main__":
    main()