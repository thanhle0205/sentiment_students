import matplotlib.pyplot as plt
from pathlib import Path

def plot_line(val_f1_scores,type = "MACRO-F1", train_f1_scores=None, save_path="/mnt/data/sudent_feedback_sentiment/student-feedback-sentiment/image/marco_f1"):
    """
    Vẽ biểu đồ đường theo dõi Macro-F1 qua từng epoch.
    
    Tham số:
    - val_f1_scores (list[float]): Danh sách điểm Macro-F1 tập validation qua các epoch.
    - train_f1_scores (list[float], optional): Danh sách điểm Macro-F1 tập train (nếu có).
    - save_path (str | Path): Đường dẫn lưu file ảnh đầu ra.
    """
    epochs = list(range(1, len(val_f1_scores) + 1))

    plt.figure(figsize=(9, 5))

    # Vẽ đường Train Macro-F1 (nếu truyền vào)
    if train_f1_scores is not None:
        plt.plot(
            epochs, train_f1_scores,
            marker="s", linestyle="--", linewidth=2, color="#1f77b4",
            label="Train Macro-F1"
        )

    # Vẽ đường Validation Macro-F1
    plt.plot(
        epochs, val_f1_scores,
        marker="o", linestyle="-", linewidth=2.5, color="#2ca02c",
        label="Validation Macro-F1"
    )

    # Đánh dấu điểm đạt đỉnh (Best Epoch) trên tập Validation
    best_idx = val_f1_scores.index(max(val_f1_scores))
    best_epoch = epochs[best_idx]
    best_score = val_f1_scores[best_idx]

    plt.scatter([best_epoch], [best_score], color="#d62728", s=90, zorder=5)
    plt.annotate(
        f"Best: {best_score:.4f} (Epoch {best_epoch})",
        xy=(best_epoch, best_score),
        xytext=(0, 12),
        textcoords="offset points",
        ha="center",
        fontweight="bold",
        color="#d62728"
    )

    # Định dạng trục và tiêu đề
    plt.title(f"Diễn biến {type} qua từng Epoch", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Epoch", fontsize=11)
    plt.ylabel(f"{type} Score", fontsize=11)
    plt.xticks(epochs)  # Hiển thị đúng số nguyên từng epoch trên trục X
    all_scores = val_f1_scores + (train_f1_scores if train_f1_scores is not None else [])
    plt.ylim(max(0.0, min(all_scores) - 0.03), min(1.0, max(all_scores) + 0.04))
    plt.grid(True, linestyle=":", alpha=0.6)

    if train_f1_scores is not None:
        plt.legend(loc="lower right", frameon=True)

    plt.tight_layout()

    # Tạo thư mục nếu chưa có và lưu ảnh
    save_file = Path(save_path)
    save_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_file, dpi=300)
    plt.close()

    print(f"Macro-F1 plot saved at: {save_file}")


def plot_lr_vs_macro_f1(list_lr, list_f1_val, list_f1_train=None, save_path=None):
  epochs = range(1, len(list_lr) + 1)

  fig, ax1 = plt.subplots(figsize=(9, 5))

  # Trục Y trái: Macro-F1
  color_f1 = "#1f77b4"
  ax1.set_xlabel("Epoch")
  ax1.set_ylabel("Macro-F1", color=color_f1)
  ax1.plot(
      epochs, list_f1_val, marker="o", color=color_f1, label="Val Macro-F1"
  )
  if list_f1_train is not None:
    ax1.plot(
        epochs,
        list_f1_train,
        marker="s",
        linestyle="--",
        color="#2ca02c",
        label="Train Macro-F1",
    )
  ax1.tick_params(axis="y", labelcolor=color_f1)
  ax1.grid(True, linestyle="--", alpha=0.4)

  # Đánh dấu điểm Val Macro-F1 tốt nhất
  best_idx = max(range(len(list_f1_val)), key=lambda i: list_f1_val[i])
  best_epoch = best_idx + 1
  best_f1 = list_f1_val[best_idx]
  ax1.scatter(best_epoch, best_f1, color="red", s=60, zorder=5)
  ax1.annotate(
      f"Best: {best_f1:.4f} (ep {best_epoch})",
      xy=(best_epoch, best_f1),
      xytext=(0, 8),
      textcoords="offset points",
      ha="center",
      fontsize=9,
      color="red",
  )

  # Trục Y phải: Learning Rate
  ax2 = ax1.twinx()
  color_lr = "#ff7f0e"
  ax2.set_ylabel("Learning Rate", color=color_lr)
  ax2.plot(
      epochs,
      list_lr,
      marker="^",
      linestyle=":",
      color=color_lr,
      label="Learning Rate",
  )
  ax2.tick_params(axis="y", labelcolor=color_lr)
  ax2.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))

  # Gộp chú thích (legend) của cả 2 trục
  lines1, labels1 = ax1.get_legend_handles_labels()
  lines2, labels2 = ax2.get_legend_handles_labels()
  ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower right")

  plt.title("Learning Rate vs Macro-F1 theo Epoch")
  plt.tight_layout()

  if save_path:
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150)
  plt.close(fig)