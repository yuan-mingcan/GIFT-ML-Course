# GIFT 关键帧选择复现与重复事件实验

机器学习课程期末作业 · 视频多模态大模型 · CVPR 2026

复现论文为 Junpeng Ma 等人的 [GIFT: Global Irreplaceability Frame Targeting for Efficient Video Understanding](https://arxiv.org/abs/2603.25072)，CVPR 2026，25610–25620 页。[论文 PDF](https://arxiv.org/pdf/2603.25072) · [作者代码](https://github.com/ylnxxts/GIFT/tree/474c7fa9d2cdb4393a1e8683d0783cdb94e73fcd)

已完成 NumPy 独立实现、1,600 条合成实验和 Video-MME 全量无字幕评测。8 帧下，GIFT 的准确率为 57.93%，比均匀采样高 4.93 个百分点。

## 研究问题与算法

当同一个人三次走进房间，回答“第二次进门后他放下了什么”需要区分外观相似、时间不同的事件。GIFT 通过判断一帧能否被更相关的帧替代，在给定预算内保留与问题有关且内容互补的画面。

给定单位化帧向量 $x_i$ 和查询向量 $q$，先将余弦相似度 $x_i^Tq$ 在当前候选池内做最小–最大归一化，得到相关性 $r_i$。有向多样性和不可替代性为

$$
D_i = \min_{j:r_j>r_i}(1-x_i^T x_j), \qquad S_i=r_iD_i.
$$

若没有相关性更高的候选帧，取当前池的最大距离。每轮按得分选取至多 9 帧，移除后重新计算，直到预算用完。最终按时间顺序送入视频模型。[独立实现](selector.py) 使用 NumPy，微小扰动和并列排序可能与 [PyTorch 原实现](https://github.com/ylnxxts/GIFT/blob/474c7fa9d2cdb4393a1e8683d0783cdb94e73fcd/gift/irreplaceability.py) 不同。

## 课程实验结果

### 1. 原论文表 1 数值复核

下列 LLaVA-Video-7B 平均分取自原论文表 1。以 64 帧基线 62.5 为分母计算相对得分，8 个数值均与论文表格一致。这是对已发表统计量的复算，不代表重新运行了大模型。

| 帧预算 | Uniform 原文均分 | GIFT 原文均分 | Uniform 相对得分 | GIFT 相对得分 | 均分增益 |
|---:|---:|---:|---:|---:|---:|
| 4 | 53.5 | 58.7 | 85.6% | 93.9% | +5.2 |
| 8 | 56.6 | 60.8 | 90.6% | 97.3% | +4.2 |
| 16 | 58.4 | 62.0 | 93.4% | 99.2% | +3.6 |
| 32 | 60.3 | 62.9 | 96.5% | 100.6% | +2.6 |

[复核脚本](check_table.py) · [结果 CSV](results/paper_check.csv)

### 2. 自主实验：相似事件重复出现时，时间距离能否改善覆盖？

在 GIFT 的帧间距离上加入时间间隔，保留原有的替代集合和分轮策略。设 $N$ 为初始候选帧数，使用原始时间序号计算

$$
d_{ij}^{\mathrm{time}} = 1-x_i^T x_j + 0.5\frac{|i-j|}{N-1}.
$$

使用种子 0 至 99 生成 100 条合成特征序列。每条包含 128 帧、8 个背景镜头、4 次短暂目标事件，每次持续 3 至 6 帧。四种方法在相同序列上比较。每个事件至少命中一帧即算覆盖。下表为各预算下的平均事件覆盖率，越高越好。

| 帧预算 | 均匀采样 | 相关性 TopK | GIFT | GIFT + 时间距离 |
|---:|---:|---:|---:|---:|
| 4 | 10.75% | 54.00% | 25.00% | 38.75% |
| 8 | 20.75% | 79.00% | 27.50% | 66.75% |
| 16 | 55.25% | 99.50% | 57.00% | 85.75% |
| 32 | 93.25% | 100.00% | 80.75% | 94.25% |

8 帧预算下，引入时间距离比 GIFT 提高 39.25 个百分点，仍比 TopK 低 12.25 个百分点。四次事件全部命中的比例从 0% 提高到 13%，TopK 达到 30%。合成目标围绕查询向量生成，相关性信号很强，因而有利于 TopK。真实视频中应进一步控制干扰事件、镜头切换和问题类型，检验覆盖率与问答准确率的关系。

[实验代码](experiment.py) · [全部指标](results/summary.csv) · [1,600 条逐次记录与帧号](results/trials.csv)

### 3. Video-MME 无字幕评测

Qwen2.5-VL-7B-Instruct，128 帧候选池，8 帧输入，900 段视频共 2,700 题。各时长组均为 900 题，所有答案均成功解析。

| 方法 | 总体 (%) | 短 | 中 | 长 |
|---|---:|---:|---:|---:|
| Uniform | 53.00 | 61.22 | 50.89 | 46.89 |
| GIFT 官方选帧器 | 57.93 | 67.78 | 57.11 | 48.89 |
| GIFT NumPy | 57.93 | 67.78 | 57.11 | 48.89 |
| GIFT+Time | 58.59 | 69.11 | 58.00 | 48.67 |

原论文表 2 对应的 Uniform 和 GIFT 得分为 53.6% 和 58.1%。本次采用自定义 PyAV 解码及答案解析，GIFT 较原文低 0.17 个百分点。官方与 NumPy 实现在 2,638 题上选帧完全一致，2,698 题上答案一致。

按视频配对重采样 10,000 次（种子 26），GIFT 相对 Uniform 提升 4.93 个百分点，95% 置信区间为 [3.11, 6.67]。时间增强净增 18 题，提升 0.67 个百分点，区间为 [−0.67, 2.00]，尚不足以确认稳定增益。差值从原始计数计算。

[评测汇总](results/video/summary.json) · [逐题配对统计](results/video/paired.csv) · [复核输出](results/video/verification.txt) · [运行环境](results/video/environment.txt)

在项目根目录安装 requirements.txt 后运行 `python verify_results.py`，无需 GPU。paired.csv 中每个匿名视频有三行，方法列以 1 表示答对，0 表示答错。same_frames 和 same_answer 分别表示官方与独立实现的帧序列和答案是否完全相同。

![合成实验中不同帧预算下的事件覆盖率](results/coverage.png)

安装 matplotlib 后运行 `python plot_coverage.py` 可从合成实验汇总表重绘上图。

## 复现方法

CPU 实验在 Python 3.12.16、NumPy 2.3.5 验证。无需模型、数据下载或外部模型 API。

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python check_table.py
python experiment.py
```

### AutoDL 单卡试跑（Python 3.12）

在已安装 CUDA 版 torch 和 torchvision 的实例中执行。脚本在数据盘建立独立虚拟环境，复用镜像的 PyTorch。默认只跑第一分包中按文件名排序的两个视频，共六题。首次下载需访问 GitHub、PyPI 和 Hugging Face。数据与模型均放在 /root/autodl-tmp/gift-data。此路径下的结果不随仓库提交。

```bash
bash autodl.sh
```

[启动入口](autodl.sh) · [评测实现](video_eval.py) · [Video-MME 数据](https://huggingface.co/datasets/lmms-eval/Video-MME)

使用 PyAV 按时间采样 128 帧，等比例缩小到长边至多 896 像素。均匀采样从该池中等间隔选帧。其余组使用相同 SigLIP 特征与问题选项。官方组调用经 Git 对象哈希校验的上游源码。Qwen2.5-VL-7B 使用 BF16 和 SDPA，固定贪心解码。与原始 lmms-eval 在解码、分辨率和选项提取上存在差异。本次全量评测在 RTX PRO 6000 Blackwell 上完成。

中断后重复同一命令。已完成题目按题号保存，默认汇总在 pilot/serial-v1/8/summary.json。修改模型或预处理时请更换 GIFT_ROOT，避免沿用旧结果。试跑成功后可执行 bash autodl.sh --full 评测全部 2700 道题，完整结果单独写入 full/serial-v1/8。完整评测需要更多磁盘与 GPU 时间，不会自动启动。

### 上游 lmms-eval 路径

GPU 评测请使用独立的 Linux Python 3.10 环境，预装与显卡匹配的 PyTorch 和 torchvision。首次需要联网获取官方仓库、模型权重和数据。以下单卡配置尚未在 GPU 上验证，显存和依赖兼容性需通过小样本运行确认。

```bash
bash benchmark.sh setup
CUDA_VISIBLE_DEVICES=0 LIMIT=6 K=8 bash benchmark.sh
CUDA_VISIBLE_DEVICES=0 K=8 bash benchmark.sh
```

[评测脚本](benchmark.sh) 固定上游提交，调用官方 lmms-eval。均匀采样直接取 8 帧，其余组从 128 帧中选择 8 帧。可用 MODEL_PATH 与 SIGLIP_PATH 指定本地权重。小样本和完整评测分别保存在 logs/videomme_8_6 和 logs/videomme_8_full，原始日志不上传。切勿将小样本分数作为完整基准结果。

## 课程附件

[算法测试](test_selector.py) · [Agent 对话节选与工作摘要](docs/agent-log.md) · [实验工作流](skills/gift-evaluation/SKILL.md)

本项目用于机器学习课程学习与复现，独立实现遵循论文及上游算法定义。官方代码在运行评测时单独下载，版权和许可归原项目所有。

### 可选的 HF-Mirror / hfd 加速

pip 优先使用清华 HTTPS 源，失败后尝试阿里云和 PyPI。PyArrow 由 pip 安装。模型和数据可单独使用 [HF-Mirror 的 hfd](https://hf-mirror.com/)。这是第三方镜像，公开资源无需令牌。按镜像站说明下载并检查 hfd.sh，将其放在数据盘，安装 aria2 和 jq 后执行

```bash
HF_ENDPOINT=https://hf-mirror.com GIFT_HFD=/root/autodl-tmp/hfd.sh bash autodl.sh
```

脚本使用 aria2c（缺失时使用 wget），仅按需下载标注和当前视频分包，模型放入 gift-data/models。中断后使用相同命令续跑。该路径与 Hugging Face 默认模型缓存分开，已经缓存模型的用户建议保持原下载方式。只设置 HF_ENDPOINT 时使用 huggingface_hub 通过镜像下载。镜像不影响 GitHub 上游文件下载。

### 8 帧课程评测与性能核对

试跑成功后执行全量评测，沿用原有数据和模型目录。

```bash
git pull --ff-only
bash autodl.sh --full --k 8
```

默认使用 serial-v1。每段视频只解码一次，逐题对 128 帧按每组 16 帧调用上游 SigLipScorer。四种方法各自以单条输入生成答案，即使帧序列相同也独立推理。同一道题、相同输入若解析出不同答案，程序会在保存该题之前停止。每题保存帧号、预测和原始输出。汇总报告未解析数、两种 GIFT 实现选帧完全相同的题数和有效答案一致的题数。并列打分及不同随机数实现可能导致两种选帧不一致。

本实验使用自定义 PyAV 解码和问答评测，涵盖官方选帧算法，未严格复刻原文全套 lmms-eval 流程。正式实验可以与原文作参考对比，报告中应披露预处理与评测差异。

可选的 --fast --batch-size 4 --verify 仅用于性能实验，检查首道新题，再使用共享视觉特征与批量生成。结果按模式和批次上限分目录保存，与旧版及课程正式结果隔离。同一模式重跑时跳过已完成的问题。模型和数据目录保持不变。
