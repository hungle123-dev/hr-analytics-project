import numpy as np
import matplotlib.pyplot as plt


def bar_plot(arr,
             labels=None,
             title="Phân bố biến",
             xlabel="Category",
             ylabel="Số lượng",
             figsize=(8, 6),
             colors=("skyblue", "salmon")):
    """
    Vẽ biểu đồ cột cho biến phân loại.

    Parameters:
    - arr: NumPy array hoặc list chứa dữ liệu phân loại (ví dụ target 0/1)
    - labels: tuple nhãn cho các giá trị (ví dụ ("Không đổi việc", "Đổi việc"))
    - title: tiêu đề biểu đồ
    - xlabel, ylabel: nhãn trục
    - figsize: kích thước biểu đồ
    - colors: tuple màu cho các cột
    """
    arr = np.array(arr)
    unique, counts = np.unique(arr, return_counts=True)

    # Nếu có labels thì dùng, nếu không thì hiển thị giá trị unique
    if labels is None:
        labels = [str(u) for u in unique]

    plt.figure(figsize=figsize)
    plt.bar(labels, counts, color=colors[:len(unique)], edgecolor="black")

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.show()




def hist_plot(arr, target,
                        bins=30,
                        labels=("Không đổi việc", "Muốn đổi việc"),
                        title="Phân bố biến số theo Target",
                        xlabel="Giá trị",
                        ylabel="Số lượng",
                        figsize=(12, 6),
                        colors=("skyblue", "salmon"),
                        switched=False):
    """
    Vẽ histogram chồng lên nhau cho biến số liên tục theo target.

    Parameters:
    - arr: mảng dữ liệu số (NumPy array hoặc list)
    - target: mảng target (0/1)
    - bins: số lượng bins
    - labels: tuple nhãn cho target (0, 1)
    - title: tiêu đề biểu đồ
    - xlabel, ylabel: nhãn trục
    - figsize: kích thước biểu đồ
    - colors: tuple màu cho từng nhóm
    """
    arr = np.array(arr, dtype=float)
    target = np.array(target, dtype=int)
    mask = ~np.isnan(arr)
    arr = arr[mask]
    target = target[mask]

    if switched:
        arr_0 = arr[target == 1]
        arr_1 = arr[target == 0]
    else:
        arr_0 = arr[target == 0]
        arr_1 = arr[target == 1]

    plt.figure(figsize=figsize)
    plt.hist([arr_0, arr_1],
             bins=bins,
             stacked=True,
             label=labels,
             color=colors,
             edgecolor="black")
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.show()



def top_counts_plot(categories, counts,
                    top_n=10,
                    title="Top N Categories theo số lượng",
                    xlabel="Category",
                    ylabel="Số lượng",
                    figsize=(12, 6),
                    color="blue",
                    marker="o",
                    rotation=45):
    """
    Vẽ biểu đồ đường (line plot) cho Top N danh mục theo số lượng.

    Parameters:
    - categories: list các tên danh mục (ví dụ: City)
    - counts: list số lượng tương ứng
    - top_n: số lượng danh mục muốn hiển thị (default=10)
    - title, xlabel, ylabel: nhãn biểu đồ
    - figsize: kích thước biểu đồ
    - color: màu đường
    - marker: kiểu marker (ví dụ: "o", "s", "^")
    - rotation: góc xoay nhãn trục X
    """
    # Lấy top N
    top_categories = categories[:top_n]
    top_counts = counts[:top_n]

    plt.figure(figsize=figsize)
    plt.plot(top_categories, top_counts, marker=marker, color=color)

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.xticks(rotation=rotation)
    plt.tight_layout()
    plt.show()



def print_value_counts(arr, name="Biến"):
    """
    In thống kê số lượng và phần trăm của từng giá trị trong mảng.

    Parameters:
    - arr: NumPy array hoặc list chứa dữ liệu (có thể là string hoặc số)
    - name: tên biến để hiển thị trong output
    """
    arr = np.array(arr)
    arr = arr[(arr != "") & (arr != "nan")]
    unique, counts = np.unique(arr, return_counts=True)
    total = len(arr)

    print(f"Thống kê cho {name}:")
    for u, c in zip(unique, counts):
        perc = (c / total) * 100
        print(f"  Giá trị: {u:<15} Số lượng: {c:<10} Phần trăm: {perc:.2f}%")


def stacked_bar_plot(cat_arr, target_arr,
                               title="Phân bố biến phân loại theo target",
                               xlabel="Category",
                               ylabel="Số lượng",
                               labels=("Không đổi việc", "Muốn đổi việc"),
                               colors=("skyblue", "salmon"),
                               figsize=(12, 6), 
                               switched=False):
    """
    Vẽ stacked bar chart cho biến phân loại theo target.

    Parameters:
    - cat_arr: mảng dữ liệu phân loại (NumPy array hoặc list)
    - target_arr: mảng target (0/1)
    - title, xlabel, ylabel: nhãn biểu đồ
    - labels: tuple nhãn cho target (0, 1)
    - colors: tuple màu cho từng nhóm
    - figsize: kích thước biểu đồ
    """
    cat_arr = np.array(cat_arr, dtype=str)
    target_arr = np.array(target_arr, dtype=int)

    # Loại bỏ giá trị rỗng
    mask = cat_arr != ""
    cat_arr = cat_arr[mask]
    target_arr = target_arr[mask]

    # Thống kê số lượng từng giá trị
    unique_vals = np.unique(cat_arr)

    # Đếm theo target
    if switched:
        counts_target0 = [np.sum((cat_arr == val) & (target_arr == 1)) for val in unique_vals]
        counts_target1 = [np.sum((cat_arr == val) & (target_arr == 0)) for val in unique_vals]
    else:
        counts_target0 = [np.sum((cat_arr == val) & (target_arr == 0)) for val in unique_vals]
        counts_target1 = [np.sum((cat_arr == val) & (target_arr == 1)) for val in unique_vals]

    # Vẽ stacked bar
    x = np.arange(len(unique_vals))
    width = 0.6

    plt.figure(figsize=figsize)
    plt.bar(x, counts_target0, width,
            label=labels[0], color=colors[0], edgecolor="black")
    plt.bar(x, counts_target1, width, bottom=counts_target0,
            label=labels[1], color=colors[1], edgecolor="black")

    plt.xticks(x, unique_vals, rotation=30)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend()
    plt.tight_layout()
    plt.show()


def grouped_bar_plot(cat_arr, group_arr, target_arr,
                               title="Phân bố biến phân loại theo nhóm và target",
                               xlabel="Category",
                               ylabel="Số lượng",
                               colors=None,
                               figsize=(14, 6),
                               rotation=20):
    """
    Vẽ biểu đồ cột nhóm (grouped bar chart) cho biến phân loại theo group và target.

    Parameters:
    - cat_arr: mảng dữ liệu phân loại chính (ví dụ: enrolled_university)
    - group_arr: mảng dữ liệu phân loại phụ (ví dụ: relevant_experience)
    - target_arr: mảng target (0/1)
    - title, xlabel, ylabel: nhãn biểu đồ
    - colors: list màu cho các nhóm (tự động nếu None)
    - figsize: kích thước biểu đồ
    - rotation: góc xoay nhãn trục X
    """
    cat_arr = np.array(cat_arr, dtype=str)
    group_arr = np.array(group_arr, dtype=str)
    target_arr = np.array(target_arr, dtype=int)

    # Loại bỏ giá trị thiếu
    mask = (cat_arr != "") & (group_arr != "")
    cat_arr = cat_arr[mask]
    group_arr = group_arr[mask]
    target_arr = target_arr[mask]

    unique_cat = np.unique(cat_arr)
    unique_group = np.unique(group_arr)
    unique_target = np.unique(target_arr)

    if colors is None:
        # Tự sinh màu nếu không truyền vào
        cmap = plt.get_cmap("tab10")
        colors = [cmap(i) for i in range(len(unique_group))]

    fig, axes = plt.subplots(1, len(unique_target), figsize=figsize, sharey=True)

    # Nếu chỉ có 1 target → axes không phải mảng
    if len(unique_target) == 1:
        axes = [axes]

    for i, t in enumerate(unique_target):
        ax = axes[i]
        x = np.arange(len(unique_cat))
        width = 0.8 / len(unique_group)  # chia đều chiều rộng

        for j, g in enumerate(unique_group):
            offset = -0.4 + j * width
            counts = [np.sum((cat_arr == u) & (group_arr == g) & (target_arr == t)) for u in unique_cat]
            ax.bar(x + offset, counts, width,
                   label=g, color=colors[j % len(colors)], edgecolor="black")

        ax.set_xticks(x)
        ax.set_xticklabels(unique_cat, rotation=rotation)
        ax.set_title(f"Target = {t}")
        ax.set_xlabel(xlabel)
        if i == 0:
            ax.set_ylabel(ylabel)
        ax.legend()

    plt.suptitle(title)
    plt.tight_layout()
    plt.show()


def count_plot(cat_arr, target_arr,
                                    title="Phân bố biến phân loại theo target",
                                    xlabel="Category",
                                    ylabel="Số lượng",
                                    labels=("Không đổi việc (Target=0)", "Muốn đổi việc (Target=1)"),
                                    colors=("skyblue", "salmon"),
                                    figsize=(12, 6),
                                    rotation=45):
    """
    Vẽ biểu đồ cột cạnh nhau (side-by-side bar chart) cho biến phân loại theo target.

    Parameters:
    - cat_arr: mảng dữ liệu phân loại (ví dụ: experience)
    - target_arr: mảng target (0/1)
    - title, xlabel, ylabel: nhãn biểu đồ
    - labels: tuple nhãn cho target (0, 1)
    - colors: tuple màu cho từng nhóm
    - figsize: kích thước biểu đồ
    - rotation: góc xoay nhãn trục X
    """
    cat_arr = np.array(cat_arr, dtype=str)
    target_arr = np.array(target_arr, dtype=int)

    # Loại bỏ giá trị thiếu
    mask = (cat_arr != "") & (cat_arr != "nan")
    cat_arr = cat_arr[mask]
    target_arr = target_arr[mask]

    # Các giá trị duy nhất
    unique_vals = np.unique(cat_arr)

    # Đếm theo target
    counts_target0 = [np.sum((cat_arr == val) & (target_arr == 0)) for val in unique_vals]
    counts_target1 = [np.sum((cat_arr == val) & (target_arr == 1)) for val in unique_vals]

    # Vẽ biểu đồ
    x = np.arange(len(unique_vals))
    width = 0.35

    plt.figure(figsize=figsize)
    plt.bar(x - width/2, counts_target0, width, label=labels[0], color=colors[0], edgecolor="black")
    plt.bar(x + width/2, counts_target1, width, label=labels[1], color=colors[1], edgecolor="black")

    plt.xticks(x, unique_vals, rotation=rotation, ha="right")
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.show()



def corr_matrix_plot(X, labels,
                     title="Correlation Matrix",
                     cmap="coolwarm",
                     figsize=(8, 6),
                     vmin=-1, vmax=1,
                     annotate=True):
    """
    Vẽ heatmap ma trận tương quan cho dữ liệu dạng NumPy.

    Parameters:
    - X: ma trận dữ liệu (NumPy array), mỗi cột là một biến
    - labels: list tên biến tương ứng với các cột
    - title: tiêu đề biểu đồ
    - cmap: bảng màu (default = "coolwarm")
    - figsize: kích thước biểu đồ
    - vmin, vmax: giới hạn màu sắc (-1 đến 1 cho tương quan)
    - annotate: nếu True thì ghi giá trị vào từng ô
    """
    # Tính ma trận tương quan
    corr_matrix = np.corrcoef(X, rowvar=False)

    # Vẽ heatmap
    plt.figure(figsize=figsize)
    im = plt.imshow(corr_matrix, cmap=cmap, vmin=vmin, vmax=vmax)

    # Ghi giá trị vào từng ô
    if annotate:
        for i in range(len(labels)):
            for j in range(len(labels)):
                plt.text(j, i, f"{corr_matrix[i, j]:.2f}",
                         ha="center", va="center", color="black")

    plt.xticks(np.arange(len(labels)), labels, rotation=45)
    plt.yticks(np.arange(len(labels)), labels)
    plt.colorbar(im)
    plt.title(title)
    plt.tight_layout()
    plt.show()
