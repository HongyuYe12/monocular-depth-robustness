# Dataset notes

Place licensed source images in `data/raw/`. Images and generated variants are intentionally excluded from Git.

For every collected image, keep a separate dataset log with at least:

- `image_id`
- source/author and license or confirmation that it is self-captured
- capture date (if relevant)
- coarse scene type: indoor/outdoor
- tags: low-light, small-object, glass, reflective, occlusion, boundary, etc.

Do not publish faces, private information, copyrighted datasets, or location metadata without permission. Remove EXIF metadata before public release when it may contain sensitive information.

## Ground Truth benchmark data

NYU Depth V2 和 KITTI 受各自数据条款约束，本仓库不会自动下载、重新分发或提交这些数据。

准备步骤：

1. 从数据集官方页面申请或下载允许使用的文件；
2. 只保留研究需要的官方测试/验证样本；
3. 将 RGB 与深度文件放在本地目录，目录本身保持 Git 忽略；
4. 复制 `ground_truth_manifest.example.csv` 为 `ground_truth_manifest.csv`；
5. 为每个场景填写 RGB、Ground Truth、深度缩放、划分和许可说明；
6. 先用一张图片运行 `depth-wild-run --limit 1`。

深度缩放示例仅用于说明格式，必须按实际下载文件的编码核对：

- 深度 PNG 若以毫米保存，`depth_scale` 通常为 `0.001`；
- KITTI 16-bit 深度若使用 1/256 米编码，`depth_scale` 通常为 `0.00390625`；
- `.npy` 已经是米制浮点数时，使用 `1.0`。

不要根据示例值猜测格式。错误的 `depth_scale` 会让所有指标失效。
