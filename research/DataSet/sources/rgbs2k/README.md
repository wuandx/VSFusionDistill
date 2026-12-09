# RGBS2K 外部数据来源

作者 Zenodo 记录提供完整图像与掩码压缩包及官方 Train/Test 名单。本目录保存已核验的 Train 名单、发布校验信息和原始压缩包。原包的下载和检验记录在 [release.json](release.json)。Test 名单和样本在外部方法与权重锁定前封存。

完整压缩包已通过 10,418,274,368 字节和作者 MD5 核验。官方 Train 的 1,576 对中，1,066 对符合双端同类单连通规则，510 对未通过这一规则。按类内 ID 固定分入训练 856 对、开发 210 对，均涵盖 10 类。 [清单与排除理由](../../../runs/sonar-teacher-cmold-2655/ap50-followup/rgbs2k/freeze.json)

用于 RGB 到声呐 CMOLD 的候选定位复验。派生检测框、开发划分和强度处理按 [外部试验](../../../experiment/plans/sonar-kd-rgbs2k-transfer.md) 执行。 [作者数据记录](https://doi.org/10.5281/zenodo.19114162) · [数据集论文](https://www.nature.com/articles/s41597-026-08847-z)

仅在作者 Train 上检查了原声呐 PGM 的强度压缩。依照后续冻结协议，正式复验的声呐输入来自原包 `SNR/Viss`，沿用相同成员和由 `SNR/Msks` 转成的框。相机输入和已拟合教师继续沿用。 [brass 输入协议](../../../experiment/plans/sonar-kd-rgbs2k-brass.md)

四份学生权重固定后于 2026-12-01 12:16 首次读取作者 [官方 Test 名单](test.txt)，3,829 字节，MD5 `6169402603eaa18b9b3a4563e2282d93`。395 对中有 272 对符合已冻结的筛选规则。最终名单记录源 Train 指纹及权重锁指纹。 [Test 成员与证明](../../../runs/sonar-teacher-cmold-2655/ap50-followup/rgbs2k-brass/official-test/freeze.json)
