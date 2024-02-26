# 一、项目介绍


&emsp;&emsp;识别心律失常的重要基础是心电图(ECG),这是代表心脏健康的基本生理电信号,限制使用深度学习进行心电信号分类的准确性的重大挑战之一是心电信号的不平衡数据分布和与深度学习相连的分类模型对噪声的非鲁棒性。本文采用特征融合的方式解决了CPSC2018数据集的不平衡问题,使用小波变换用于类间融合,并根据融合的结果生成训练特征库和测试集特征库,原始训练数据和测试数据分别与训练集和测试集的特征库相结合,形成新的训练数据和测试数据,然后使用新创建的数据集对心电图模型进行训练和性能测试,该方法在公共数据集CPSC2018上基于LeNet、VGG16、Inception和LSTM进行,下图展示是项目进行的总流程,下面将进行详细介绍。


![图1.1 项目总流程](https://just-do-it.vip/w2h/mutiple_upload/ECG%20F1.png)


<p align="center">图1.1 项目总流程</p>



# 二、数据介绍
## 1、来源及数量分布介绍

&emsp;&emsp;本文使用的数据主要来自于中国生理信号挑战赛2018(以下简称CPSC2018),为了补充数据较少的类别数据,我们引入了一些其他数据集的数据,数据来源和分布如表2.1所示。毋庸置疑,正常类型的数据样本最多,是排名第二的RBBB的5.8倍,是最少的STE的46.6倍,图2.1展示了原始样本的数量分布，为了避免严重的数据不平衡影响模型,在实验中,我们用213作为STE的标准样本量。也就是说,每个类别中只有213个样本作为实验的原始数据。对于样本数量较多的类别,将随机选择213个样本。


<p align="center">表2.1  数据来源和分布表</p>

<div align="center">

|        | CPSC2018 | G12EC | PTB-XL | Chaman-Shaoxing | Ningbo | Total |
| :----: | :------: | :---: | :----: | :-------------: | :----: | :---: |
|   AF   |   1044   |  77   |   35   |       422       |   0    | 1578  |
| I-AVB  |   722    |  64   |   1    |        0        |   1    |  788  |
|  LBBB  |   190    |  25   |   13   |        0        |   0    |  228  |
| Normal |   981    | 1752  |  1287  |      1366       |  4542  | 9928  |
|  PAC   |   638    |   3   |   0    |        0        |   1    |  642  |
|  PVC   |   748    |   0   |   0    |        0        |   0    |  748  |
|  RBBB  |   1629   |  72   |   0    |        0        |   0    | 1701  |
|  STD   |   824    |   2   |   0    |        0        |   0    |  826  |
|  STE   |   209    |   4   |   0    |        0        |   0    |  213  |
| Total  |   6985   | 1999  |  1336  |      1788       |  4544  | 16652 |

</div>

<div align="center">
  <img src="https://just-do-it.vip/w2h/mutiple_upload/samples.png" />
</div>

<p align="center">图2.1 原始样本的数量分布图</p>

## 2、数据获取
项目使用的数据较大，保存在网盘中提供下载：
* 1）原始数据（包含附加实验的噪声数据）


链接：https://pan.baidu.com/s/1RmcdvQPr0P7pdJx6bgC8QA?pwd=xsgw 
提取码：xsgw 
--来自百度网盘超级会员V6的分享


<div align="center">
  <img src="https://just-do-it.vip/w2h/mutiple_upload/tree_Data_For_Testing.jpg" />
</div>

<p align="center">图2.2 原始数据结构图</p>

&emsp;&emsp;原始数据共139GB，其文件结构如图2.2所示，第一个文件夹Clean_Signals_From_5Datasets中存储的是基础实验的数据，存储在*.mat矩阵当中，从文件名称很容易区分出训练集和测试集；

&emsp;&emsp;第二个文件夹Noisy_Signals_From_5Datesets_For_Testing下有两个文件夹，分别为Test1和Test2，

* 其中Test1中存储的是Clean_Signals_From_5Datasets中两个文件分别加入噪声得来，

通过用BW、EM、MA噪声破坏文件夹Clean_Signals_From_5Datasets中的干净数据而生成的噪声数据。噪声数据文件中包含20个SNR级别，包括-27、-18、-12、-10、-9、-8、-7、-6、-5、-4、-3、-2、-1、0、1、2、3、6、9dB。注意，在一定SNRis下，被某种类型的噪声破坏的噪声数据的可能性相等（概率为1/60）；

* Test2则由Clean_Signals_From_5Datasets下的mat dat_te_raw15000_5datasets_ver2.mat加入噪声得来，

根据文件夹Clean_Signals_From_5Datasets中的干净数据文件'at_dat_te_raw_15000_5dataset_ver2.mat'生成20个有噪声的数据文件。每个有噪声的文件只有一个SNR级别,20个文件的SNR分别为-27、-18、-12、-10、-9、-8、-7、-6、-5、-4、-3、-2、-1、0、1、2、3、6、9、12 dB。注意，被某种类型的噪声破坏的有噪声数据的可能性相等（概率为1/3）

* 2）经过特征库生成直接用于训练和测试的数据

链接：https://pan.baidu.com/s/17WThwyIS79a9n3GKR1ae-g?pwd=kfed 
提取码：kfed 
--来自百度网盘超级会员V6的分享




# 三、安装配置
## 1、安装环境
```
# 将yaml文件中的配置安装至创建的虚拟环境(与导出的环境同名)
conda env create -f environment.yaml
```
note:进行实验时使用的电脑信息如下:

<p align="center">表3.1  训练电脑配置信息</p>

<div align="center">
	
| 系统  |  CPU  | 内存 |    GPU    |
| :---: | :---: | :--: | :-------: |
| win10 | 5960X | 32GB | Tesla K80 |
	
</div>

* ## 2、项目部署
&emsp;&emsp;图3.1显示了kaggle/BuildForTest目录的结构，现将这几个文件的作用阐述如下：
* ClearErrorData.ipynb：清除原始数据中的错误、缺损严重的数据
* Generate_Libs_for_Train.ipynb：生成训练集特征库
* Generate_Libs_for_Test.ipynb：生成测试集特征库
* Generate_Train_Test_Data.ipynb：生成新的训练数据和测试数据


&emsp;&emsp;在TenthBuild目录下的重要文件作用介绍如下：

* MultipleModels.ipynb：训练模型
* MultipleModelPredict.ipynb：测试模型


<div align="center">
  <img src="https://just-do-it.vip/w2h/mutiple_upload/tree_directory.jpg" />
</div>

<p align="center">图3.1 kaggle目录结构</p>

* ## 附加实验
&emsp;&emsp;在NoiseDeal文件夹下的是附加实验，利用本文提出的算法对干净数据进行加噪的数据进行分类，NoiseDeal/FirstDeal-07-04文件夹下的jupyter文件须按照如下顺序执行

1. Process-Data_For_Testing.ipynb 
2. ClearErrorData_Multiple_Folder_0704.ipynb
3. Generate_Libs_for_Train.ipynb
4. Generate_Test_Lib_from_Train_Libs.ipynb
5. Generate_Train_Test_Data.ipynb
6. Generate_Test_Data_from_clean_0704.ipynb
7. MultipleModels.ipynb
8. MultipleModelPredict_0704.ipynb
9. MultipleModelPredict_data_denoi_0704.ipynb
10. MultipleModelPredict_data_denoi_for_clean_model_0704.ipynb
11. MultipleModelPredict_RW_0704.ipynb

* ## note
&emsp;&emsp;正确填写数据地址很重要，在本项目中涉及原始数据、特征库数据以及处理之后用于实验的数据，需要理清楚他们之间的关系以及处理顺序。

# 四、数据预处理
## 步骤1)
&emsp;&emsp;首先对样本数量最小的类进行清洗,然后以清洗后的样本数量为阈值,假设其阈值为n,对于其他样本数量大于的类,在这些类中随机抽取清洗后的n个样本作为当前类的数据。清理过程如算法1所示。

<div align="center">
  <img src="https://just-do-it.vip/w2h/mutiple_upload/%E7%AE%97%E6%B3%951.jpg" />
</div>

<p align="center">图4.1 算法1</p>

## 步骤2)
&emsp;&emsp;被选中的样本将进行两两融合的操作,任意一个被选中的样本只能不重复地与除自身之外的其他被选中样本融合,本质上是一个排列组合,融合规则如图4.2所示,类 k中n个样本分别表示为 $\[x_k^0,x_k^1,x_k^2,......,x_k^{n - 1}\]$ 

<div align="center">
  <img src="https://just-do-it.vip/w2h/mutiple_upload/fusing_pailie.jpg" />
</div>
<p align="center">图4.2 融合规则示意图</p>


图4.2中  $x_0^{(i,(0))}$  的表示第0类中下标为 的样本和下标为 的样本融合而成的数据。如果一个类别中的n个样本都参与融合,按照既定的规则将会产生 个新的数据,这样产生的数据量非常大,因此我们需要指定类内融合的比例δ,δ=1时,意味着所有的样本都要进行相互融合,  $\delta  \in (0,1)$  时,则在类内随机选取  $n*\delta$  个样本进行融合。

## 步骤3)
&emsp;&emsp;等数量的各类样本经过类内融合得到每个类别的数量都为 $\frac{{n\delta (n\delta  - 1)}}{2}$ 的新数据,这些新数据是样本特征的中间形态,生成这些新数据的目的是为了生成训练集特征库和测试集特征库。

## 步骤4)
&emsp;&emsp;在这个步骤中,我们将对上一步所得到的结果再一次进行融合,不过与步骤3)不同的是,本次融合是在每一个类中将多个由步骤3)产生的新数据融合成另一个新数据,这就是训练集的一个特征库。要由多个数据融合成为一个数据的原因是训练集的特征库数量需要得到控制,数量过多容易导致算法的计算量急剧增大,所以我们要在尽量保留数据特征的同时将数据量降低。我们设每个类别要生成的特征库数量为 $p$ ,那么在每个类别中将采用不放回式采样的方法选取 $\left\lfloor {\frac{{n\delta (n\delta  - 1)}}{{2p}}} \right\rfloor$ 个数据融合成为一个特征库,在进行小波变换时,在频域上采用加权平均的方法进行计算。设 $m = \left\lfloor {\frac{{n\delta (n\delta  - 1)}}{{2p}}} \right\rfloor$ 对于类别 我们进行如图4.3的操作。

<div align="center">
  <img src="https://just-do-it.vip/w2h/mutiple_upload/generate_train_libs.jpg" />
</div>
<p align="center">图4.3 生成训练集特征库</p>

## 步骤5)
&emsp;&emsp;在这个步骤中,我们将由步骤4)生成的每一类的训练集特征库在频域上加权平均融合成一个特征库,融合过程与图4.3所示的流程类似。

## 步骤6)
&emsp;&emsp;在这个步骤中,我们对由步骤1)选择出来的样本进行划分,在实验中,训练集和验证集占比80%,测试集占比20%。

## 步骤7)
&emsp;&emsp;经过步骤4)和步骤5)两个步骤,我们已经得到了训练集特征库和测试集特征库,现在我们将步骤6)划分的训练集和测试集分别和训练集特征库和测试集特征库融合生成新的训练数据和测试数据,详细过程如图4.4所示,在该图中, $x_k^i$($i$ 表示类$k$的样本下标)与 $p$ 个训练集特征库融合将得到$p$个训练样本。

<div align="center">
  <img src="https://just-do-it.vip/w2h/mutiple_upload/Generate_train_data.jpg" />
</div>
<p align="center">图4.4 生成训练集合验证集</p>

&emsp;&emsp;每个类别中原始训练集的总数量为 $\frac{4}{5}n$ ,和与本类相匹配的 $p$ 个训练集特征库融合之后,产生的训练数据样本为 $\frac{4}{5}np$ 个。产生测试数据的规则于此相同,每个类别只有一个测试集特征库,所以产生的测试数据样本为 $\frac{n}{5}$ 个。


&emsp;&emsp;最后,我们将得到训练集和验证集经过五折交叉和标准化之后输入到VGG16、Lenet5、Resnet50、Inception、LSTM网络中,得到训练的模型,进行测试时将10得到的测试数据经过标准化后输入到训练好的模型中,得到测试结果。


### note1 
&emsp;&emsp;步骤1)到步骤6)分别对应图1.1的1到6,步骤7)包含图1.1中的7、8、9、10.

### note2
&emsp;&emsp;为了保证样本量的统一性和信息的完整性,cpsc2018的数据采集持续了6到60秒。我们分析了每段样本的高斯分布的平均值,发现它接近于5000。我们用2.1节中描述的方法对样本进行处理,最终将每个样本重塑为(12,5000)

# 五、训练和测试
* ## 模型选择
&emsp;&emsp;在我们的实验中,我们选择了VGG16、LeNet5、Inception和LSTM作为我们的训练模型。VGG16是一个经典的卷积神经网络模型,由于其深度结构,可以提取更高层次的特征。在分析心电图(ECG)信号时,这个特征特别有用,因为心电图信号可能包含许多不同的频率和振幅。VGG16可以从原始信号中提取这些特征,并将其编码为更高层次的特征,使其更容易识别不同的心脏疾病或异常情况。LeNet5是一个相对简单的卷积神经网络模型,由于其浅层结构,在训练速度和计算资源方面更有效率。心电图信号作为具有高维度和高复杂性的时间序列数据,可以受益于卷积神经网络的使用,以有效地提取关键特征,促进进一步的信号处理。Inception可以同时提取不同时间尺度的特征,这对于捕捉心电信号中的各种特征特别有用,因为不同的特征可能出现在不同的时间尺度。LSTM是一种递归神经网络模型,可以处理序列数据,如时间序列数据。在心电图信号分析中,LSTM可以接受按时间顺序排列的输入信号,并从中提取与时间有关的特征。由于心电图信号是时间序列信号,LSTM可以很好地捕捉其时间特征。

* ## 模型验证
&emsp;&emsp;在本实验中,选择准确率、损失率、召回率、精确度、ROC和AUC作为模型性能的评价指标。


* ## 结果展示
<div align="center">
  <img src="https://just-do-it.vip/w2h/mutiple_upload/train_log_vgg16_lenet5.jpg" />
</div>

<p align="center">图5.1 VGG16,LeNet5训练日志</p>

<div align="center">
  <img src="https://just-do-it.vip/w2h/mutiple_upload/train_log_inception_lstm.jpg" />
</div>

<p align="center">图5.2 Inception,LSTM训练日志</p>

<div align="center">
  <img src="https://just-do-it.vip/w2h/mutiple_upload/test_result.jpg" />
</div>


<p align="center">图5.3 VGG16,LeNet5,Inception,LSTM在测试集上的混淆矩阵</p>


<p align="center">表5.1 VGG16,LeNet5,Inception,LSTM在测试集上的准确率</p>

<div align="center">
	
|           | VGG16 | LeNet-5 | Inception | LSTM |
| :-------: | :---: | :-----: | :-------: | :--: |
|   AF(0)   | 0.97  |  0.98   |   0.99    | 0.96 |
| I-AVB(1)  | 0.88  |  0.97   |   0.95    | 0.91 |
|  LBBB(2)  | 0.95  |  0.97   |   0.95    | 0.95 |
| Normal(3) | 0.96  |  0.96   |   0.99    | 0.94 |
|  PAC(4)   | 0.98  |  0.96   |   0.95    | 0.85 |
|  PVC(5)   | 0.95  |  0.93   |   0.96    | 0.88 |
|  RBBB(6)  | 0.97  |  0.97   |   0.98    | 0.94 |
|  STD(7)   | 0.68  |  0.84   |   0.92    | 0.68 |
|  STE(8)   | 0.88  |  0.93   |   0.93    | 0.77 |
|    All    | 0.94  |  0.95   |   0.98    | 0.92 |
	
</div>



# 六、加强实验

&emsp;&emsp;为了验证算法的鲁棒性,我们在样本中按一定比例加入BW、EM和MA噪声,包括20种噪声强度,范围从-27dB到12dB:-27dB、-18dB、-12dB、-10dB、-9dB、-8dB、-7dB、-6dB、-5dB、-4dB、-3dB、-2dB、-1dB、0dB、1dB、2dB、3dB、6dB、9dB和12dB。然后我们用这些数据进行测试,评估算法的性能。

&emsp;&emsp;图6.1和图6.2展示了在此算法下使用VGG16、LeNet5、Inception和LSTM模型，分别对加入12dB和-7dB噪声的数据进行测试的混淆矩阵。我们可以看到，随着噪声的增加，模型的准确性也在下降。


<div align="center">
  <img src="https://just-do-it.vip/w2h/mutiple_upload/The%20confusion%20matrix%20of%20the%20testing%20of%20data%20with%2012dB%20noise%20added%20in%20the%20VGG16,%20LeNet5,%20Inception,%20and%20LSTM%20models1.jpg" />
</div>


<div align="center">
  <img src="https://just-do-it.vip/w2h/mutiple_upload/The%20confusion%20matrix%20of%20the%20testing%20of%20data%20with%2012dB%20noise%20added%20in%20the%20VGG16,%20LeNet5,%20Inception,%20and%20LSTM%20models1.jpg" />
</div>

<p align="center">图6.1 VGG16、LeNet5、Inception和LSTM模型中加入12dB噪声的数据测试的混淆矩阵</p>


<div align="center">
  <img src="https://just-do-it.vip/w2h/mutiple_upload/The%20confusion%20matrix%20of%20the%20testing%20of%20data%20with%20-7dB%20noise%20added%20in%20the%20VGG16,%20LeNet5,%20Inception,%20and%20LSTM%20models.jpg" />
</div>



<div align="center">
  <img src="https://just-do-it.vip/w2h/mutiple_upload/The%20confusion%20matrix%20of%20the%20testing%20of%20data%20with%20-7dB%20noise%20added%20in%20the%20VGG16,%20LeNet5,%20Inception,%20and%20LSTM%20models1.jpg" />
</div>

<p align="center">图6.2 VGG16、LeNet5、Inception和LSTM模型中加入-7dB噪声的数据测试的混淆矩阵</p>

# 授权
# 致谢
