# 第二意见核验单（gpt-6.2-sol 只读）

## 核验对象
- D:\\agent_workspace\\水下\\声呐目标检测_workflow\\experiment\\plans\\cmold-instance-aligned-kd-2077.md（冻结协议）
- D:\\agent_workspace\\水下\\声呐目标检测_workflow\\experiment\\archive\\cmold-2077-paper-alignment\\kd_instance.py
- D:\\agent_workspace\\水下\\声呐目标检测_workflow\\experiment\\archive\\cmold-2077-paper-alignment\\run_instance.py
- D:\\agent_workspace\\水下\\声呐目标检测_workflow\\experiment\\archive\\cmold-2077-paper-alignment\\make_permutation.py
- 参考实现（已验收，勿改）：rank_kd_runtime.py、sonar_2655_combinations_runtime.py、objective.py、run.py、common.py，同目录或 tools/baselines/。

## 请回答的问题（逐条给出 是/否/部分，并引用文件行号）
1. D 臂教师侧：`instance_pairs` 选出的格点是否严格满足"相机 GT 框内 且 教师对象性 ≥ .10"？格点中心的计算是否与 YOLOX 的 prior 约定一致（`priors[:, :2] + .5 * priors[:, 2:]`）？
2. D 臂学生侧：`install_positive_capture` 在 `loss_obj` 的 forward **pre**-hook 上读 `args[1]`，这个张量在 YOLOXHead.loss_by_feat 中是否就是 SimOTA 正样本掩码？`reshape(-1, 8400)` 的顺序是否与 `flatten_rank_inputs` 的格点顺序一致（stride 8→16→32，层内行优先）？
3. 损失：`instance_responses` 的 objectness 项与分类项是否与 C 臂 `cmold_responses` 逐项等价（同样是 .5×MSE、.5×T²×KL、T=2、按图归一化后对 batch 取均值）？学生侧不应 detach、教师侧应 detach（`before_train_iter` 的 no_grad 是否足够）？
4. E 臂：`Permutation.before_train_iter` 换入的 donor 相机图与 `data_samples_camera` 是否来自同一 donor？`kd_instance.py` 里 `assert [s.sample_id ...] == list(camera['sample_id'])` 是否足以证明教师看到的是 donor 图而不是原图？
5. E 臂的对照逻辑：D 与 E 的教师输出集合、目标数与损失权重是否相同？差别是否仅在于"相机图与相机框是否属于同一时刻"？
6. 钩子时序：SonarMirror(HIGHEST) → Permutation(NORMAL) → InstanceAlignedKD(NORMAL) 的 before_train_iter 是否能保证 KD 钩子拿到的是置换后的 teacher_batch？两个 NORMAL 优先级的钩子按注册顺序执行是否成立（mmengine 的注册顺序规则）？
7. `PaperHard.install` 与 `install_positive_capture` 同时挂在 `loss_obj` 上是否冲突？重复调用 `PaperHard().before_train(runner)` 是否会叠挂归一化钩子（干跑里 E 臂 loss_obj 0.0001 的疑似原因）？
8. 置换表：轮转构造是否保证同类、跨录音、双射、无自环？`table_sha256` 的算法是否与 run_instance.py 的核对一致？

## 输出要求
- 每个问题给出结论 + 文件行号证据 + 若有问题给出最小修改建议。
- 不要修改任何文件。
