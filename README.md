# ImMPI 论文项目页

论文 **Remote Sensing Novel View Synthesis With Implicit Multiplane Representations** 的英文静态项目页。Yongchang Wu、Zhengxia Zou、Zhenwei Shi；IEEE Transactions on Geoscience and Remote Sensing，2022。

网站：[https://sunshinewyc.github.io/ImMPI/](https://sunshinewyc.github.io/ImMPI/)

本分支 `project_page` 使用独立根提交，与研究代码所在的 `main` 分支历史独立；无需合并到 `main`。网站直接维护 HTML、CSS 和 JavaScript，没有前端构建要求，不依赖外网字体。

## 本地预览与检查

需要 Python 3.9+，在项目目录运行：

```powershell
python scripts/preview.py --port 8765
```

打开 [本地项目页](http://127.0.0.1:8765/)。服务仅绑定本机、仅提供 `site/`。端口被占用时换一个空闲端口，Ctrl+C 停止。

```powershell
python scripts/check_site.py
python scripts/check_site.py --release
```

修改文字、数据或素材后，按 `AGENTS.md` 对照论文并检查浏览器显示。`--release` 同时核对网站信息、资源公开标记及文件边界。

## 文件分工

- `site/`：唯一部署目录，包含网页、样式、脚本及已批准公开的局部图表和演示视频。
- `site/assets/manifest.json`：展示媒体登记。
- `release.json`：正式网址、目标仓库、分支及内容验收状态。
- `.github/workflows/pages.yml`：仅由 `project_page` 更新触发，检查通过后仅上传 `./site`。
- `scripts/`：本地预览和发布前检查。
- `NOTICE.md`：模板来源及许可说明。

原论文全文、`materials/`、`PROJECT_BRIEF.md`、`notes/`、`.local-preview/` 为本地工作材料，不跟踪、不部署。

## 发布与维护

GitHub Pages 的发布来源为 **GitHub Actions**。在 `project_page` 分支中完成内容与浏览器验收后，显式选择需要的文件提交，再正常推送到 `origin/project_page`。不要强推，不更改默认分支，不向 `main` 合并网页历史。

正式发布必须等待目标提交的 “Publish project page” 工作流成功，并核对线上 HTML、样式、脚本、图片和视频。仅推送成功不代表网站已上线。回退使用新的撤销提交。

页面保留模板来源和许可；研究图表、媒体、代码和数据保留各自权利。论文全文不包含在本分支中。
