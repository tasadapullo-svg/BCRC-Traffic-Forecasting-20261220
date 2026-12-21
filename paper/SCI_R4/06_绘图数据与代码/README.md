# R4 图表使用说明

先看 00_R4_Review.pdf。01、02 为七张主图的 600 dpi PNG 和矢量 PDF，热图与高密度图层采用栅格嵌入。03、04 为五张正文三线表及八组附表的 Word 和 PDF。05 为英文图题和表注。06 为图表底稿及生成代码。07 为三轮核查记录。

请将本目录放在 BCRC-Traffic-Forecasting-20261220 旁。脚本从该项目读取大体积逐时点预测、历史档案和原版绘图代码。压缩包提供现成图表及派生数据，未重复打包原始雷达记录和预测缓存。

在 06 目录依次执行 pass1.py、derive.py、pass2.py、history_check.py、crosscheck.py、fig1.py、plots.py。原项目 Python 环境需含 numpy、pandas、matplotlib、scipy、diptest、torch 和 scikit-learn。安装 Times New Roman。用含 python-docx、pypdf、pypdfium2、Pillow、numpy 和 pandas 的环境运行 tables.py 和 captions.py。Windows 下用 Word 执行 export.ps1 转 PDF，再运行 pass3.py 核对并合并。view.py、figcheck.py 仅供本机预览。原版图 2 从 SCI_R3 复制。运行前保留原始项目的目录结构。
