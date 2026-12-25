# Point-GCC: Geometry-Color Contrast
[![PWC](https://img.shields.io/endpoint.svg?url=https://paperswithcode.com/badge/point-gcc-universal-self-supervised-3d-scene/unsupervised-3d-semantic-segmentation-on)](https://paperswithcode.com/sota/unsupervised-3d-semantic-segmentation-on?p=point-gcc-universal-self-supervised-3d-scene)\
[![PWC](https://img.shields.io/endpoint.svg?url=https://paperswithcode.com/badge/point-gcc-universal-self-supervised-3d-scene/3d-object-detection-on-s3dis)](https://paperswithcode.com/sota/3d-object-detection-on-s3dis?p=point-gcc-universal-self-supervised-3d-scene)\
[![PWC](https://img.shields.io/endpoint.svg?url=https://paperswithcode.com/badge/point-gcc-universal-self-supervised-3d-scene/3d-object-detection-on-sun-rgbd-val)](https://paperswithcode.com/sota/3d-object-detection-on-sun-rgbd-val?p=point-gcc-universal-self-supervised-3d-scene)\
[![PWC](https://img.shields.io/endpoint.svg?url=https://paperswithcode.com/badge/point-gcc-universal-self-supervised-3d-scene/3d-object-detection-on-scannetv2)](https://paperswithcode.com/sota/3d-object-detection-on-scannetv2?p=point-gcc-universal-self-supervised-3d-scene)

> [**Point-GCC: Universal Self-supervised 3D Scene Pre-training via Geometry-Color Contrast**](https://arxiv.org/abs/2305.19623) <br>
> [Guofan Fan](https://github.com/Asterisci), [Zekun Qi](https://scholar.google.com/citations?user=ap8yc3oAAAAJ), [Wenkai Shi](https://github.com/yibai-shi) and [Kaisheng Ma](http://group.iiis.tsinghua.edu.cn/~maks/leader.html) <br>

**[Code](./code/)** · [Installation](./code/README.md#installation) · [Pre-training](./code/README.md#pre-train) · [Fine-tuning](./code/README.md#fine-tuning) · [Project page](https://asterisci.github.io/Point-GCC/)

We added the [Point-GCC implementation](https://github.com/Asterisci/Point-GCC/commit/70f94d783c76bceacdfec41359f40697debaac9e) to `main` on October 29, 2023. This pre-release corresponds to the [arXiv preprint](https://arxiv.org/abs/2305.19623) and may differ from the final paper.

## Point-GCC
![paper](./fig/overview.png)

## News

- 🎉 July 2024 — Point-GCC was accepted at ACM Multimedia 2024.
- 🔥 October 2023 — We shared the [pre-release code](./code/README.md) for the preprint.
- 💥 June 2023 — Check out our previous work [**Language-Assisted 3D**](https://arxiv.org/abs/2211.14091), [**ACT**](https://arxiv.org/abs/2212.08320), and [**ReCon**](https://arxiv.org/abs/2302.02318), which have been accepted by AAAI, ICLR, and ICML 2023 respectively.

## Cite

If you find our work helpful for your research. Please consider citing our paper.

```
@article{point-gcc,
  title={{Point-GCC:} Universal Self-supervised 3D Scene Pre-training via Geometry-Color Contrast},
  author={Fan, Guofan and Qi, Zekun and Shi, Wenkai and and Ma, Kaisheng},
  journal={arXiv preprint arXiv:2305.19623},
  year={2023}
}
```

## Acknowledgement

Our code is based on [MMDetection3D](https://github.com/open-mmlab/mmdetection3d/). Thanks for their wonderful work!

## License

Point-GCC is released under the MIT License. See the [LICENSE](./LICENSE) file for more details.
