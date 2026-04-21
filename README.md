# Smart Waste Segregator 🗑️

An AI-powered automated waste sorting system that uses **Computer Vision** and **Embedded Systems** to identify and segregate waste into recyclable and non-recyclable categories in real-time.

---

## 🚀 Project Overview
This project bridges the gap between software and hardware by utilizing **TensorFlow** for image classification and an **ESP32** microcontroller for mechanical actuation. It is designed to automate waste management, reduce human error, and improve recycling efficiency.

## 🌟 Key Features
* **Real-time Classification:** Uses a pre-trained Keras model to detect waste types via webcam with high accuracy.
* **Automated Hardware Sorting:** Seamlessly communicates with an ESP32 via serial protocol to trigger mechanical flaps.
* **Modular Design:** Easy to retrain and update classes as needed.
* **End-to-End Integration:** Connects machine learning inference directly to physical hardware.

## 🛠️ Tech Stack

| Category | Technology |
| :--- | :--- |
| **Software** | Python, TensorFlow, OpenCV, PySerial |
| **Hardware** | ESP32 Development Board, SG90 Micro Servos |
| **Tools** | VS Code, Git, GitHub, Arduino IDE |

---

## ⚙️ Hardware Setup
* **Servo 1 (Recyclable):** Connect the signal wire to **GPIO 18**.
* **Servo 2 (Non-Recyclable):** Connect the signal wire to **GPIO 19**.
* **Power:** Servos are powered via a 5V/6V external battery source. 
* **Common Ground:** Ensure the battery ground is connected to the ESP32 ground pin.

## 🚀 Installation & Setup

### 1. Prerequisites
Ensure you have **Python 3.12 or 3.13** installed on your system.

### 2. Setup Environment
Clone the repository and set up your virtual environment:

```bash
# Create a virtual environment
py -3.13 -m venv venv

# Activate the environment
# On Windows:
venv\Scripts\activate

# Install dependencies
python -m pip install tensorflow opencv-python pyserial numpy
```

3.Usage

   1. Connect your ESP32 to your computer via USB.

   2. Ensure your keras_model.h5 and labels.txt are in the root project folder.

   3. Update the SERIAL_PORT in waste_classifier.py to match your COM port (check Device Manager).

   4. Run the application:
      ```bash
      python waste_classifier.py
      ```

🛠️ Development Notes

This project was developed as a solo initiative to explore the intersection of Deep Learning and IoT.

During the development process, I utilized AI coding assistants to help generate boilerplate code, debug complex dependency issues, and structure the system architecture. All hardware assembly, final code integration, system testing, and project documentation were performed and verified by me.

  👨‍💻Author
  
   Daksh Upadhyay

  📜 License

This project is created for educational and demonstration purposes. Feel free to modify and use it for learning, research, and hackathons!
