import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import numpy as np


class KMeansSegmentation:
    """Thuật toán K-means clu stering được implement tối ưu với vectorization"""

    def __init__(self, n_clusters=3, max_iterations=100, tolerance=1e-4):
        self.n_clusters = n_clusters
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.centroids = None

    def initialize_centroids(self, data):
        """Bước 1: Khởi tạo centroids ngẫu nhiên từ dữ liệu"""
        print(f"Bước 1: Khởi tạo {self.n_clusters} centroids ngẫu nhiên")
        random_indices = np.random.choice(data.shape[0],
                                          size=self.n_clusters,
                                          replace=False)
        centroids = data[random_indices].astype(float)
        print(f"  - Đã khởi tạo centroids với shape: {centroids.shape}")
        return centroids

    def calculate_distances(self, data, centroids):
        """Bước 2: Tính khoảng cách Euclidean - """
        print("Bước 2: Tính khoảng cách (vectorized)")


        diff = data[:, np.newaxis, :] - centroids[np.newaxis, :, :]
        # diff shape: (n_samples, n_clusters, n_features)

        # Tính khoảng cách Euclidean
        distances = np.sqrt(np.sum(diff ** 2, axis=2))
        # distances shape: (n_samples, n_clusters)

        print(f"  - Ma trận khoảng cách có shape: {distances.shape}")
        return distances

    def assign_clusters(self, distances):
        """Bước 3: Gán mỗi điểm vào cụm có centroid gần nhất"""
        print("Bước 3: Gán điểm vào cụm gần nhất")
        labels = np.argmin(distances, axis=1)
        print(f"  - Đã gán {len(labels)} điểm vào các cụm")
        return labels

    def update_centroids(self, data, labels):
        """Bước 4: Cập nhật centroids - VECTORIZED"""
        print("Bước 4: Cập nhật centroids")

        new_centroids = np.zeros((self.n_clusters, data.shape[1]))

        for i in range(self.n_clusters):
            cluster_points = data[labels == i]

            if len(cluster_points) > 0:
                new_centroids[i] = np.mean(cluster_points, axis=0)
            else:
                new_centroids[i] = self.centroids[i]
                print(f"  - Cảnh báo: Cụm {i} không có điểm nào")

        print(f"  - Đã cập nhật {self.n_clusters} centroids")
        return new_centroids

    def check_convergence(self, old_centroids, new_centroids):
        """Bước 5: Kiểm tra điều kiện dừng"""
        centroid_shift = np.sum(np.abs(new_centroids - old_centroids))
        return centroid_shift < self.tolerance

    def fit_predict(self, data):
        """Chạy thuật toán K-means hoàn chỉnh"""
        print("\n" + "=" * 60)
        print(f"BẮT ĐẦU THUẬT TOÁN K-MEANS VỚI K={self.n_clusters}")
        print("=" * 60)

        # Bước 1: Khởi tạo centroids
        self.centroids = self.initialize_centroids(data)

        # Lặp cho đến khi hội tụ hoặc đạt max_iterations
        for iteration in range(self.max_iterations):
            print(f"\n--- Vòng lặp {iteration + 1} ---")

            # Bước 2: Tính khoảng cách (VECTORIZED - NHANH HƠN)
            distances = self.calculate_distances(data, self.centroids)

            # Bước 3: Gán cụm
            labels = self.assign_clusters(distances)

            # Bước 4: Cập nhật centroids
            new_centroids = self.update_centroids(data, labels)

            # Bước 5: Kiểm tra hội tụ
            if self.check_convergence(self.centroids, new_centroids):
                print(f"\n✓ Thuật toán đã hội tụ sau {iteration + 1} vòng lặp")
                self.centroids = new_centroids
                break

            self.centroids = new_centroids
        else:
            print(f"\n! Đạt giới hạn {self.max_iterations} vòng lặp")

        # Tính lại labels cuối cùng
        distances = self.calculate_distances(data, self.centroids)
        labels = self.assign_clusters(distances)

        print("\n" + "=" * 60)
        print("KẾT THÚC THUẬT TOÁN K-MEANS")
        print("=" * 60 + "\n")

        return labels


class ImageSegmentationApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Phân đoạn ảnh với K-means (Tối ưu vectorized)")
        self.root.geometry("1000x750")

        self.original_image = None
        self.segmented_image = None
        self.image_array = None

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

        # Label và slider cho số cụm K
        tk.Label(control_frame, text="Số cụm (K):",
                 font=("Arial", 10)).pack(side=tk.LEFT, padx=10)

        self.k_var = tk.IntVar(value=3)
        self.k_slider = tk.Scale(control_frame, from_=2, to=10,
                                 orient=tk.HORIZONTAL,
                                 variable=self.k_var,
                                 length=200)
        self.k_slider.pack(side=tk.LEFT, padx=5)

        # Nút phân đoạn
        btn_segment = tk.Button(control_frame, text="Phân đoạn ảnh",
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
        log_frame = tk.LabelFrame(self.root, text="Chi tiết thuật toán",
                                  font=("Arial", 10, "bold"))
        log_frame.pack(side=tk.TOP, fill=tk.X, padx=10, pady=5)

        self.log_text = tk.Text(log_frame, height=8, font=("Courier", 9))
        self.log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5, pady=5)

        scrollbar = tk.Scrollbar(log_frame, command=self.log_text.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.log_text.config(yscrollcommand=scrollbar.set)

        # Frame hiển thị ảnh
        image_frame = tk.Frame(self.root)
        image_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Frame ảnh gốc
        original_frame = tk.LabelFrame(image_frame, text="Ảnh gốc",
                                       font=("Arial", 10, "bold"))
        original_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)

        self.original_label = tk.Label(original_frame, text="Chưa có ảnh",
                                       bg="gray90")
        self.original_label.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        # Frame ảnh đã phân đoạn
        segmented_frame = tk.LabelFrame(image_frame, text="Ảnh đã phân đoạn",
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

    def load_image(self):
        """Tải ảnh từ file"""
        file_path = filedialog.askopenfilename(
            title="Chọn ảnh",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.gif")]
        )

        if file_path:
            # Đọc ảnh bằng PIL
            self.original_image = Image.open(file_path)
            # Chuyển sang RGB nếu cần
            if self.original_image.mode != 'RGB':
                self.original_image = self.original_image.convert('RGB')

            # Resize ảnh nếu quá lớn (để tăng tốc xử lý)
            max_dimension = 800
            if max(self.original_image.size) > max_dimension:
                self.original_image.thumbnail((max_dimension, max_dimension),
                                              Image.Resampling.LANCZOS)
                self.log_message(f"⚠ Đã resize ảnh xuống {self.original_image.size} để tăng tốc")

            # Chuyển sang numpy array
            self.image_array = np.array(self.original_image)

            # Hiển thị ảnh gốc
            self.display_image(self.original_image, self.original_label)

            self.log_text.delete(1.0, tk.END)
            self.log_message(f"✓ Đã tải ảnh: {file_path}")
            self.log_message(f"  Kích thước: {self.image_array.shape}")
            messagebox.showinfo("Thành công", "Đã tải ảnh thành công!")

    def segment_image(self):
        """Phân đoạn ảnh bằng K-means tối ưu"""
        if self.image_array is None:
            messagebox.showwarning("Cảnh báo", "Vui lòng tải ảnh trước!")
            return

        try:
            self.log_text.delete(1.0, tk.END)
            self.log_message("Bắt đầu phân đoạn ảnh...\n")

            # Lấy số cụm K
            k = self.k_var.get()

            # Lấy kích thước ảnh
            h, w, c = self.image_array.shape
            self.log_message(f"Kích thước ảnh: {h}x{w}x{c}")
            self.log_message(f"Số cụm K: {k}\n")

            # Chuyển ảnh từ 3D (h, w, c) sang 2D (h*w, c)
            image_2d = self.image_array.reshape((h * w, c))
            self.log_message(f"Đã reshape ảnh từ {self.image_array.shape} -> {image_2d.shape}\n")

            # Tạo đối tượng K-means và chạy thuật toán
            kmeans = KMeansSegmentation(n_clusters=k, max_iterations=50)

            # Redirect stdout để bắt print từ KMeans
            import sys
            from io import StringIO
            old_stdout = sys.stdout
            sys.stdout = StringIO()

            # Chạy K-means
            labels = kmeans.fit_predict(image_2d)

            # Lấy output và restore stdout
            output = sys.stdout.getvalue()
            sys.stdout = old_stdout
            self.log_message(output)

            # Lấy màu của các centroids (làm tròn về số nguyên)
            centroids = kmeans.centroids.astype(int)

            # Tạo ảnh phân đoạn bằng cách thay mỗi pixel bằng màu centroid của cụm
            self.log_message("Tạo ảnh đầu ra...")
            segmented_2d = centroids[labels]

            # Reshape về kích thước ảnh gốc
            self.segmented_image = segmented_2d.reshape((h, w, c))

            self.log_message(f"✓ Hoàn thành! Ảnh đã được phân đoạn thành {k} cụm màu.")

            # Hiển thị ảnh đã phân đoạn
            segmented_pil = Image.fromarray(self.segmented_image.astype(np.uint8))
            self.display_image(segmented_pil, self.segmented_label)

            messagebox.showinfo("Thành công", f"Đã phân đoạn ảnh thành {k} cụm!")

        except Exception as e:
            self.log_message(f"\n✗ LỖI: {str(e)}")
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
            image_to_save = Image.fromarray(self.segmented_image.astype(np.uint8))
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