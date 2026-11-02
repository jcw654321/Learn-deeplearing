import fasttext

def directly_train():
    model = fasttext.train_supervised('./data/cooking_train.txt')

    result1 = model.predict('how can i quickly and accurately dice vegetables ?')
    print(f"result1:{result1}")
    result2 = model.predict('how much does potato starch affect a cheese sauce recipe ')
    print(f"result2:{result2}")

    result3 = model.test('./data/cooking_valid.txt')
    print(f"模型在测试集上的结果为{result3}")

def train_preprocess_data():
    model = fasttext.train_supervised('./data/cooking.pre.train')

    result1 = model.predict('how can i quickly and accurately dice vegetables ?')
    print(f"result1:{result1}")
    result2 = model.predict('how much does potato starch affect a cheese sauce recipe ')
    print(f"result2:{result2}")

    result3 = model.test('./data/cooking.pre.valid')
    print(f"模型在测试集上的结果为{result3}")

def train_alter_para():
    model = fasttext.train_supervised('./data/cooking.pre.train',epoch = 25,lr = 1.0,loss = 'hs',wordNgrams = 2)

    result1 = model.predict('how can i quickly and accurately dice vegetables ?')
    print(f"result1:{result1}")
    result2 = model.predict('how much does potato starch affect a cheese sauce recipe ')
    print(f"result2:{result2}")

    result3 = model.test('./data/cooking.pre.valid')
    print(f"模型在测试集上的结果为{result3}")

def train_auto_alter_para():
    model =fasttext.train_supervised(
        input = './data/cooking.pre.train',
        autotuneValidationFile = './data/cooking.pre.valid',
        autotuneDuration = 10
    )
    result1 = model.predict('how can i quickly and accurately dice vegetables ?')
    print(f"result1:{result1}")
    result2 = model.predict('how much does potato starch affect a cheese sauce recipe ')
    print(f"result2:{result2}")

    result3 = model.test('./data/cooking.pre.valid')
    print(f"模型在测试集上的结果为{result3}")

    model.save_model('model/fasttext_model.model')
    model2 = fasttext.load_model('model/fasttext_model.model')

def multi_label_train():
    model = fasttext.train_supervised('./data/cooking.pre.train',epoch = 25,lr = 0.1,loss = 'ova',wordNgrams = 2) #多标签分类损失函数用ova
    result1 = model.predict('how can i quickly and accurately dice vegetables ?', k=1, threshold=0.5)  #选取k个概率大于threshold的标签
    print(f"result1:{result1}")
    result2 = model.predict('how much does potato starch affect a cheese sauce recipe ', k=2, threshold=0.5)
    print(f"result2:{result2}")

    result3 = model.test('./data/cooking.pre.valid')
    print(f"模型在测试集上的结果为{result3}")

if __name__ == "__main__":
    directly_train()
    train_preprocess_data()#用处理后数据训练结果
    train_alter_para()
    train_auto_alter_para()
    multi_label_train()