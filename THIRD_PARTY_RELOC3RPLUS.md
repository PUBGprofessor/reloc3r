# Third-party attribution

Reloc3r+ 的视觉消歧分类逻辑参考并改编自 **Doppelgangers++: Improved Visual
Disambiguation with Geometric 3D Features**（Xiangli et al.）的公开实现，特别是
`mast3r/catmlp_dpt_head.py`、`mast3r/inference.py`、`mast3r/training.py` 和
`mast3r/datasets/doppelgangers.py`。参考项目仓库：
<https://github.com/PUBGprofessor/doppelgangers-plusplus>。

参考项目文件声明采用 **CC BY-NC-SA 4.0**。本项目新增代码没有复制参考项目的
权重或数据；它直接读取用户指定的 DG++ 数据目录，并在 Reloc3r 原有模型上实现
共享分类头。分发或商业使用时请同时遵守原论文、参考仓库和数据集各自的许可条件。
