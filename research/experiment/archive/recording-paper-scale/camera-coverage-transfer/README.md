# 光学教师覆盖对照的传输材料

2026-12-04 将下列六项从 `D:/agent_workspace/` 原名移至本目录。材料创建于 2026-11-27，对应[光学教师覆盖对照实验](../../../../runs/recording-paper-scale/camera-coverage-controlled/)。

| 名称 | 内容 |
|---|---|
| `cc_package/`、`cc_package.tar` | 部署目录及其 tar 包，含 YOLOX 权重、实验数据和脚本 |
| `venv_chunks/` | PyTorch 与 CUDA 等运行环境的 8 个 tar 分包 |
| `cfiles.tar` | 训练脚本及 2,501 张训练、600 张验证的相机数据清单 |
| `ev.tar` | 评估脚本 evaluate_camera_contrast_dev.py |
| `dpkg.tar` | 3,085 张训练、600 张验证的相机数据清单 |
