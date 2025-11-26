import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import numpy as np


class OtsuThresholding:
    """Thuật toán Otsu được tối ưu với vectorization"""

    def __init__(self):
        self.histogram = None
        self.probabilities = None
        self.threshold = None

    def calculate_histogram(self, image):
        """Tính histogram - VECTORIZED"""
        print("Đang tính histogram...")

        # NumPy tính histogram tự động (nhanh hơn vòng lặp 100 lần)
        histogram, _ = np.histogram(image.flatten(), bins=256, range=(0, 256))

        return histogram

    def step1_calculate_probabilities(self, image):
        """
        Bước 1: Tính lược đồ xác suất hóa của ảnh đầu vào
        pi = ni/MN với i=0,1,...,L-1
        """
        print("\n" + "=" * 70)
        print("BƯỚC 1: Tính lược đồ xác suất hóa")
        print("=" * 70)

        # Tính histogram - VECTORIZED
        self.histogram = self.calculate_histogram(image)

        # Tổng số pixel MN
        M, N = image.shape
        total_pixels = M * N

        print(f"Kích thước ảnh: M={M}, N={N}")
        print(f"Tổng số pixel: MN = {total_pixels}")
        print(f"Số mức xám L: 256 (từ 0 đến 255)")

        # Tính xác suất pi = ni/MN - VECTORIZED
        self.probabilities = self.histogram / total_pixels

        print(f"\nĐã tính xác suất cho {len(self.probabilities)} mức xám")
        print("Ví dụ một số giá trị:")
        for i in [0, 50, 100, 150, 200, 255]:
            if self.histogram[i] > 0:
                print(f"  p[{i}] = {self.histogram[i]}/{total_pixels} = {self.probabilities[i]:.6f}")

        return self.probabilities

    def step2_cumulative_probability(self, k):
        """
        Bước 2: Tính tổng tích lũy P1(k) với k=0,...,L-1
        P1(k) = Σ(i=0 đến k) pi
        """
        P1_k = np.sum(self.probabilities[0:k + 1])
        return P1_k

    def step3_cumulative_mean(self, k):
        """
        Bước 3: Tính trung bình tích lũy đến mức k là m(k)
        m(k) = Σ(i=0 đến k) i.pi
        """
        # VECTORIZED: tính tổng trực tiếp
        indices = np.arange(k + 1)
        m_k = np.sum(indices * self.probabilities[0:k + 1])
        return m_k

    def step4_global_mean(self):
        """
        Bước 4: Tính trung bình cường độ toàn cục mG
        mG = Σ(i=0 đến L-1) i.pi
        (cường độ trung bình của toàn bộ ảnh)
        """
        # VECTORIZED
        indices = np.arange(256)
        mG = np.sum(indices * self.probabilities)
        return mG

    def step5_between_class_variance(self, k, m_k, mG, P1_k):
        """
        Bước 5: Tính phương sai giữa các nhóm
        σ²B(k) = [mG.P1(k) - m(k)]² / [P1(k)[1 - P1(k)]]
        """
        numerator = (mG * P1_k - m_k) ** 2
        denominator = P1_k * (1 - P1_k)

        # Tránh chia cho 0
        if denominator == 0:
            return 0

        variance = numerator / denominator
        return variance

    def step6_find_optimal_threshold(self):
        """
        Bước 6: Ngưỡng Otsu k* là giá trị k thỏa mãn σ²B(k) đạt cực đại
        Nếu cực đại không duy nhất thì k* là trung bình các giá trị k
        """
        print("\n" + "=" * 70)
        print("BƯỚC 2-6: Tính tổng tích lũy, trung bình và tìm ngưỡng tối ưu")
        print("=" * 70)

        # Bước 4: Tính trung bình toàn cục trước
        mG = self.step4_global_mean()
        print(f"\nBước 4: Cường độ trung bình toàn cục mG = {mG:.4f}")

        # Mảng lưu phương sai cho mỗi k
        variances = np.zeros(256)

        print("\nBước 2, 3, 5: Tính P1(k), m(k) và σ²B(k) cho từng k...")

        # VECTORIZED: Tính tất cả P1(k) và m(k) cùng lúc
        indices = np.arange(256)

        # Cumulative sum cho P1(k)
        P1 = np.cumsum(self.probabilities)

        # Cumulative sum cho m(k)
        m = np.cumsum(indices * self.probabilities)

        # Tính variance cho tất cả k - VECTORIZED
        for k in range(256):
            P1_k = P1[k]
            m_k = m[k]

            variance = self.step5_between_class_variance(k, m_k, mG, P1_k)
            variances[k] = variance

            # In một số giá trị mẫu
            if k % 50 == 0 or k == 255:
                print(f"  k={k:3d}: P1(k)={P1_k:.4f}, m(k)={m_k:.4f}, σ²B(k)={variance:.4f}")

        print("\nBước 6: Tìm ngưỡng k* sao cho σ²B(k*) đạt cực đại...")

        # Tìm giá trị phương sai lớn nhất
        max_variance = np.max(variances)
        print(f"  Phương sai cực đại: σ²B_max = {max_variance:.4f}")

        # Tìm tất cả k có phương sai cực đại
        optimal_thresholds = np.where(variances == max_variance)[0]

        print(f"  Các giá trị k đạt cực đại: {optimal_thresholds}")

        # Nếu có nhiều cực đại, lấy trung bình
        if len(optimal_thresholds) > 1:
            self.threshold = int(np.mean(optimal_thresholds))
            print(f"  Có {len(optimal_thresholds)} cực đại → k* = trung bình = {self.threshold}")
        else:
            self.threshold = optimal_thresholds[0]
            print(f"  Cực đại duy nhất → k* = {self.threshold}")

        print("\n" + "=" * 70)
        print(f"KẾT QUẢ: Ngưỡng Otsu tối ưu k* = {self.threshold}")
        print("=" * 70)

        return self.threshold, variances

    def apply_threshold(self, image):
        """Áp dụng ngưỡng để phân đoạn ảnh - VECTORIZED"""
        print(f"\nÁp dụng ngưỡng k* = {self.threshold} để phân đoạn ảnh...")

        # VECTORIZED: không cần vòng lặp
        binary_image = np.where(image > self.threshold, 255, 0).astype(np.uint8)

        print("✓ Hoàn thành phân đoạn!")
        return binary_image


class ImageSegmentationApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Phân đoạn ảnh với thuật toán Otsu (Tối ưu)")
        self.root.geometry("1100x800")

        self.original_image = None
        self.gray_image = None
        self.segmented_image = None

        self.create_widgets()

    def create_widgets(self):
        # Frame điều khiển
        control_frame = tk.Frame(self.root, padx=10, pady=10)
        control_frame.pack(side=tk.TOP, fill=tk.X)

        # Nút tải ảnh
        btn_load = tk.Button(control_frame, text="Tải ảnh lên",
                             command=self.load_image,
                             bg="#4CAF50", fg="white",
                             font=("Arial", 10, "bold"),
                             padx=15, pady=5)
        btn_load.pack(side=tk.LEFT, padx=5)

        # Nút phân đoạn
        btn_segment = tk.Button(control_frame, text="Phân đoạn Otsu",
                                command=self.segment_image,
                                bg="#2196F3", fg="white",
                                font=("Arial", 10, "bold"),
                                padx=15, pady=5)
        btn_segment.pack(side=tk.LEFT, padx=5)

        # Nút lưu ảnh
        btn_save = tk.Button(control_frame, text="Lưu ảnh đầu ra",
                             command=self.save_image,
                             bg="#FF9800", fg="white",
                             font=("Arial", 10, "bold"),
                             padx=15, pady=5)
        btn_save.pack(side=tk.LEFT, padx=5)

        # Text widget để hiển thị log
        log_frame = tk.LabelFrame(self.root, text="Chi tiết thuật toán Otsu",
                                  font=("Arial", 10, "bold"))
        log_frame.pack(side=tk.TOP, fill=tk.X, padx=10, pady=5)

        self.log_text = tk.Text(log_frame, height=12, font=("Courier", 9))
        self.log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5, pady=5)

        scrollbar = tk.Scrollbar(log_frame, command=self.log_text.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.log_text.config(yscrollcommand=scrollbar.set)

        # Frame hiển thị ảnh
        image_frame = tk.Frame(self.root)
        image_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Frame ảnh gốc
        original_frame = tk.LabelFrame(image_frame, text="Ảnh gốc (Grayscale)",
                                       font=("Arial", 10, "bold"))
        original_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)

        self.original_label = tk.Label(original_frame, text="Chưa có ảnh",
                                       bg="gray90")
        self.original_label.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        # Frame ảnh đã phân đoạn
        segmented_frame = tk.LabelFrame(image_frame, text="Ảnh phân đoạn (Binary)",
                                        font=("Arial", 10, "bold"))
        segmented_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5)

        self.segmented_label = tk.Label(segmented_frame, text="Chưa có ảnh",
                                        bg="gray90")
        self.segmented_label.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

    def log_message(self, message):
        """Ghi log vào text widget"""
        self.log_text.insert(tk.END, message + "\n")
        self.log_text.see(tk.END)
        self.root.update()

    def rgb_to_grayscale(self, rgb_image):
        """Chuyển ảnh RGB sang grayscale - VECTORIZED"""
        print("Chuyển đổi ảnh RGB sang Grayscale...")
        print("Công thức: Gray = 0.299*R + 0.587*G + 0.114*B")


        gray = np.dot(rgb_image[..., :3], [0.299, 0.587, 0.114]).astype(np.uint8)

        print(f"✓ Đã chuyển ảnh {rgb_image.shape} → {gray.shape}")
        return gray

    def load_image(self):
        """Tải ảnh từ file"""
        file_path = filedialog.askopenfilename(
            title="Chọn ảnh",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.gif")]
        )

        if file_path:
            # Đọc ảnh bằng PIL
            self.original_image = Image.open(file_path)

            # Chuyển sang RGB
            if self.original_image.mode != 'RGB':
                self.original_image = self.original_image.convert('RGB')

            # Chuyển sang numpy array
            rgb_array = np.array(self.original_image)

            # Xóa log cũ
            self.log_text.delete(1.0, tk.END)
            self.log_message(f"✓ Đã tải ảnh: {file_path}")
            self.log_message(f"  Kích thước RGB: {rgb_array.shape}\n")

            # Redirect stdout
            import sys
            from io import StringIO
            old_stdout = sys.stdout
            sys.stdout = StringIO()

            # Chuyển sang grayscale - VECTORIZED
            self.gray_image = self.rgb_to_grayscale(rgb_array)

            # Lấy output
            output = sys.stdout.getvalue()
            sys.stdout = old_stdout
            self.log_message(output)

            # Hiển thị ảnh grayscale
            gray_pil = Image.fromarray(self.gray_image)
            self.display_image(gray_pil, self.original_label)

            messagebox.showinfo("Thành công", "Đã tải và chuyển ảnh sang grayscale!")

    def segment_image(self):
        """Phân đoạn ảnh bằng thuật toán Otsu"""
        if self.gray_image is None:
            messagebox.showwarning("Cảnh báo", "Vui lòng tải ảnh trước!")
            return

        try:
            self.log_text.delete(1.0, tk.END)
            self.log_message("BẮT ĐẦU THUẬT TOÁN OTSU\n")

            # Redirect stdout
            import sys
            from io import StringIO
            old_stdout = sys.stdout
            sys.stdout = StringIO()

            # Tạo đối tượng Otsu và chạy thuật toán
            otsu = OtsuThresholding()

            # Bước 1: Tính xác suất
            otsu.step1_calculate_probabilities(self.gray_image)

            # Bước 2-6: Tìm ngưỡng tối ưu
            threshold, variances = otsu.step6_find_optimal_threshold()

            # Áp dụng ngưỡng
            self.segmented_image = otsu.apply_threshold(self.gray_image)

            # Lấy output
            output = sys.stdout.getvalue()
            sys.stdout = old_stdout
            self.log_message(output)

            # Hiển thị ảnh phân đoạn
            segmented_pil = Image.fromarray(self.segmented_image)
            self.display_image(segmented_pil, self.segmented_label)

            messagebox.showinfo("Thành công",
                                f"Đã phân đoạn ảnh!\nNgưỡng Otsu k* = {threshold}")

        except Exception as e:
            import traceback
            self.log_message(f"\n✗ LỖI: {str(e)}")
            self.log_message(traceback.format_exc())
            messagebox.showerror("Lỗi", f"Có lỗi xảy ra: {str(e)}")

    def save_image(self):
        """Lưu ảnh đã phân đoạn"""
        if self.segmented_image is None:
            messagebox.showwarning("Cảnh báo",
                                   "Vui lòng phân đoạn ảnh trước khi lưu!")
            return

        file_path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG files", "*.png"),
                       ("JPEG files", "*.jpg"),
                       ("All files", "*.*")]
        )

        if file_path:
            # Lưu ảnh
            image_to_save = Image.fromarray(self.segmented_image)
            image_to_save.save(file_path)

            self.log_message(f"\n✓ Đã lưu ảnh tại: {file_path}")
            messagebox.showinfo("Thành công", f"Đã lưu ảnh tại: {file_path}")

    def display_image(self, image, label):
        """Hiển thị ảnh trên label"""
        # Resize ảnh để vừa với label
        max_size = 350
        image_copy = image.copy()
        image_copy.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)

        # Chuyển đổi sang PhotoImage
        photo = ImageTk.PhotoImage(image_copy)

        # Cập nhật label
        label.config(image=photo, text="")
        label.image = photo


# Chạy ứng dụng
if __name__ == "__main__":
    root = tk.Tk()
    app = ImageSegmentationApp(root)
    root.mainloop()