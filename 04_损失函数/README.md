# 损失函数笔记

损失函数（也叫成本函数、代价函数、误差函数、目标函数）用来衡量模型拟合情况。

## 分类问题
- 多分类交叉熵损失：`nn.CrossEntropyLoss`
- 二分类交叉熵损失：`nn.BCELoss`

## 回归问题
- MAE：Mean Absolute Error，平均绝对误差
- MSE：Mean Squared Error，均方误差
- Smooth L1：结合 MAE 与 MSE 的优点做出优化
