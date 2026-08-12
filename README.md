# liftfeat_onnx

## Usage

```
python3 script/lift_feat_onnx_extract.py image.jpg
python3 script/lift_feat_onnx_matching.py image1.jpg image2.jpg
```

## Pre-built FBoW Vocabulary

A pre-built FBoW vocabulary (`liftfeat.fbow`) generated from LiftFeat descriptors is [here](https://github.com/ymd-stella/liftfeat_onnx/releases/download/v1.0.0/liftfeat.fbow).

## License

This project is licensed under the [Apache License 2.0](LICENSE).

### Acknowledgement

The ONNX models provided in this repository are converted from the original PyTorch weights of [LiftFeat](https://github.com/lyp-deeplearning/LiftFeat/tree/main/weights), which is also licensed under the Apache License 2.0.

## References

- [LiftFeat](https://github.com/lyp-deeplearning/LiftFeat)
- [FBoW](https://github.com/stella-cv/FBoW)
