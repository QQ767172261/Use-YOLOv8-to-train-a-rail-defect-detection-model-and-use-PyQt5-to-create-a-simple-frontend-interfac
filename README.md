 ![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/7053e3fc07fa48cfb439525106ce7034.png)
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/8cedf01360e0415998644f73ce9a6bdf.png)
4020张 4类  【铁轨轨道缺陷检测YOLO数据集】共【4020】张，按照8比2划分为训练集和验证集，其中训练集【3216】张，验证集【804】张，
 
模型分为【4】类，分类为：【'Spalling', 'Squat', 'Wheel Burn', 'Corrugation'】 每个类别的图片数量和标注框数量如下：
 Spalling: 图片数【1506】，标注框数【2208】 Squat: 图片数【1710】，标注框数【2949】 Wheel Burn: 图片数【474】，标注框数【546】 Corrugation: 图片数【987】，标注框数【1452】 据集，![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/48d9faa501094366be88a2a31717c0b8.png)


数据集YOLOv5-v11通用![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/156ad79ba1fe4b5dafb2f2a6dc7ae985.png)
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/7806eef681094b84a2c514a13bf9b1bf.png)
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/219a5c4ffecc4659ae9d58a2c7f1e496.png)
好的，让我们继续详细介绍如何使用YOLOv8训练铁轨轨道缺陷检测模型，并使用PyQt5创建一个前端界面来展示检测结果。我们将从数据集准备、模型训练、模型测试、模型替换以及前端界面开发等方面进行详细介绍。

### 1. 数据集准备

确保你的数据集已经按照YOLO格式标注，并且数据集结构如下：

```
railway_defects/
│
├── images/
│   ├── train/
│   ├── val/
│   └── test/
│
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
│
└── data.yaml
```

#### 数据配置文件 (`data.yaml`)

创建一个`data.yaml`文件，用于配置数据集：

```yaml
train: ./railway_defects/images/train
val: ./railway_defects/images/val
test: ./railway_defects/images/test

nc: 4  # 类别数量（4类）
names: ['Spalling', 'Squat', 'Wheel Burn', 'Corrugation']  # 类别名称
```

### 2. 训练模型

使用以下命令训练YOLOv8模型：

```bash
python train.py --data ./railway_defects/data.yaml --img 640 --batch 16 --epochs 100 --name yolov8_railway_defects --weights yolov8n.pt
```

### 3. 训练代码

为了更好地管理和跟踪训练过程，我们可以编写一个简单的Python脚本来执行训练：

```python
import os

def train_yolo():
    # 检查YOLOv8是否已经安装
    try:
        from ultralytics import YOLO
    except ImportError:
        print("YOLOv8 not found. Installing...")
        os.system("pip install ultralytics")
        from ultralytics import YOLO

    # 检查数据集路径
    data_path = './railway_defects/data.yaml'
    if not os.path.exists(data_path):
        print(f"Data configuration file {data_path} not found.")
        return

    # 检查权重文件路径
    weights_path = 'yolov8n.pt'
    if not os.path.exists(weights_path):
        print(f"Weights file {weights_path} not found.")
        return

    # 训练模型
    model = YOLO(weights_path)
    model.train(data=data_path, imgsz=640, batch=16, epochs=100, name='yolov8_railway_defects')

if __name__ == "__main__":
    train_yolo()
```

### 4. PyQt5前端界面

接下来，我们将使用PyQt5创建一个简单的前端界面，用于显示实时检测结果，并支持模型替换。

#### PyQt5界面代码

```python
import sys
from PyQt5.QtWidgets import QApplication, QMainWindow, QLabel, QVBoxLayout, QWidget, QPushButton, QFileDialog
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import QTimer
import cv2
from ultralytics import YOLO

class RailwayDefectDetectionApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Railway Defect Detection System")
        self.setGeometry(100, 100, 800, 600)

        self.central_widget = QWidget(self)
        self.setCentralWidget(self.central_widget)

        self.layout = QVBoxLayout(self.central_widget)

        self.image_label = QLabel(self)
        self.layout.addWidget(self.image_label)

        self.load_button = QPushButton("Load Image", self)
        self.load_button.clicked.connect(self.load_image)
        self.layout.addWidget(self.load_button)

        self.detect_button = QPushButton("Detect", self)
        self.detect_button.clicked.connect(self.detect_defects)
        self.layout.addWidget(self.detect_button)

        self.model_button = QPushButton("Load Model", self)
        self.model_button.clicked.connect(self.load_model)
        self.layout.addWidget(self.model_button)

        self.model = None

    def load_image(self):
        file_dialog = QFileDialog()
        file_dialog.setFileMode(QFileDialog.ExistingFile)
        if file_dialog.exec_():
            file_name = file_dialog.selectedFiles()[0]
            self.image = cv2.imread(file_name)
            self.update_image()

    def update_image(self):
        if self.image is not None:
            height, width, channel = self.image.shape
            bytes_per_line = 3 * width
            q_image = QImage(self.image.data, width, height, bytes_per_line, QImage.Format_BGR888)
            self.image_label.setPixmap(QPixmap.fromImage(q_image))

    def load_model(self):
        file_dialog = QFileDialog()
        file_dialog.setFileMode(QFileDialog.ExistingFile)
        if file_dialog.exec_():
            file_name = file_dialog.selectedFiles()[0]
            self.model = YOLO(file_name)
            print(f"Loaded model: {file_name}")

    def detect_defects(self):
        if self.image is not None and self.model is not None:
            results = self.model(self.image)
            for result in results:
                boxes = result.boxes
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    label = box.cls[0].item()
                    confidence = box.conf[0].item()

                    # 绘制边界框
                    cv2.rectangle(self.image, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                    cv2.putText(self.image, f"{self.model.names[int(label)]}: {confidence:.2f}", (int(x1), int(y1) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

            self.update_image()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = RailwayDefectDetectionApp()
    window.show()
    sys.exit(app.exec_())
```

### 总结

通过上述步骤，你可以使用YOLOv8训练铁轨轨道缺陷检测模型，并使用PyQt5创建一个简单的前端界面来显示实时检测结果。该界面支持用户加载自定义模型，从而实现检测目标的自定义。确保数据集结构正确，标注文件格式正确，并且路径配置正确。
