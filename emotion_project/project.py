import cv2
import mediapipe as mp
import numpy as np
import time

# 初始化Mediapipe
mp_face_mesh = mp.solutions.face_mesh


class EmotionDetector:
    def __init__(self):
        # 定义关键点索引
        self.LIP_TOP = 13
        self.LIP_BOTTOM = 14
        self.LIP_LEFT = 78
        self.LIP_RIGHT = 308

        # 使用英文情绪标签
        self.emotions_english = {
            "neutral": "Neutral",
            "happy": "Happy",
            "surprised": "Surprised",
            "sad": "Sad",
            "angry": "Angry"
        }

        # 情绪历史
        self.emotion_history = []
        self.max_history = 5

    def detect_emotion(self, landmarks, image_shape):
        """检测情绪"""
        h, w = image_shape[:2]

        # 计算关键距离
        # 嘴唇垂直距离
        lip_top = landmarks[self.LIP_TOP]
        lip_bottom = landmarks[self.LIP_BOTTOM]
        lip_height = abs(lip_bottom.y - lip_top.y) * h

        # 嘴唇水平距离
        lip_left = landmarks[self.LIP_LEFT]
        lip_right = landmarks[self.LIP_RIGHT]
        lip_width = abs(lip_right.x - lip_left.x) * w

        # 情绪判断 - 使用英文
        # 开心：嘴角上扬，嘴唇较宽
        if lip_width > 65 and lip_height > 18:
            emotion = "happy"
        # 惊讶：嘴唇张开较大
        elif lip_height > 25:
            emotion = "surprised"
        # 生气：嘴唇紧闭
        elif lip_height < 4:
            emotion = "angry"
        # 中性：所有特征适中
        else:
            emotion = "neutral"

        # 添加到历史记录
        self.emotion_history.append(emotion)
        if len(self.emotion_history) > self.max_history:
            self.emotion_history.pop(0)

        # 返回最常见的情绪
        if len(self.emotion_history) >= 3:
            from collections import Counter
            most_common = Counter(self.emotion_history).most_common(1)[0][0]
            return self.emotions_english[most_common]

        return self.emotions_english[emotion]


def main():
    """主函数，可被其他模块调用"""
    # 初始化检测器
    emotion_detector = EmotionDetector()

    # 开启摄像头
    cap = cv2.VideoCapture(0)

    # 设置摄像头
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    # 设置运行时间（秒）
    run_duration = 400
    start_time = time.time()

    # 收集结果
    emotion_results = []

    # 使用面部网格模型
    with mp_face_mesh.FaceMesh(
            max_num_faces=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5) as face_mesh:

        while cap.isOpened():
            # 检查是否超过运行时间
            if time.time() - start_time > run_duration:
                print(f"\n运行时间已到 {run_duration} 秒，程序结束")
                break

            success, image = cap.read()
            if not success:
                print("无法读取摄像头")
                continue

            # 处理图像
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(image_rgb)

            detected_emotion = "No Face"

            # 如果检测到面部
            if results.multi_face_landmarks:
                for face_landmarks in results.multi_face_landmarks:
                    # 检测情绪
                    detected_emotion = emotion_detector.detect_emotion(
                        face_landmarks.landmark,
                        image.shape
                    )
                    emotion_results.append(detected_emotion)

            # 在图像上显示情绪
            cv2.putText(image, f"Emotion: {detected_emotion}",
                        (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.0,
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA)

            # 显示剩余时间
            remaining_time = run_duration - (time.time() - start_time)
            cv2.putText(image, f"Time: {remaining_time:.1f}s",
                        (20, 100),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA)

            # 显示图像
            cv2.imshow('Facial Emotion Recognition', image)

            # 按ESC退出
            if cv2.waitKey(5) & 0xFF == 27:
                print("\n用户手动退出")
                break

    # 释放资源
    cap.release()
    cv2.destroyAllWindows()

    # 返回检测结果摘要
    if emotion_results:
        from collections import Counter
        emotion_counts = Counter(emotion_results)
        most_common_emotion = emotion_counts.most_common(1)[0][0]
        return {
            'total_frames': len(emotion_results),
            'emotion_counts': dict(emotion_counts),
            'most_common_emotion': most_common_emotion,
            'detection_summary': f"检测到 {len(emotion_results)} 帧，最常见情绪: {most_common_emotion}"
        }
    else:
        return {
            'total_frames': 0,
            'emotion_counts': {},
            'most_common_emotion': 'No Face Detected',
            'detection_summary': "未检测到面部"
        }


if __name__ == "__main__":
    # 当直接运行时，执行主函数
    result = main()
    print("\n=== 检测结果 ===")
    print(f"总帧数: {result['total_frames']}")
    print(f"情绪统计: {result['emotion_counts']}")
    print(f"最常见情绪: {result['most_common_emotion']}")