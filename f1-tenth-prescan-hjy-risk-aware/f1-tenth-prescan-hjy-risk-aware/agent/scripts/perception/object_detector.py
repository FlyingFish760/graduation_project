#!/usr/bin/env python3
import rospy
from sensor_msgs.msg import Image
from std_msgs.msg import String
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose
from vision_msgs.msg import BoundingBox2D
from std_msgs.msg import Header
# from utils.rostools import set_subscribers


from cv_bridge import CvBridge
import cv2
from ultralytics import YOLO
import ros_numpy


class ObjectDetector:
    def __init__(self):
        rospy.init_node("object_detector", anonymous=True)

        # Load YOLO model
        model_path = "/home/student/catkin_ws/src/f1-tenth-prescan-hjy/agent/scripts/perception/last.pt"
        self.model = YOLO(model_path)

        self.cvBridge = CvBridge()

        # Set subscribers
        self.sub_image = rospy.Subscriber("/image", Image, self.image_callback)

        # Set publishers
        self.pub_detection = rospy.Publisher("/detections", Detection2DArray, queue_size=10)

        rospy.loginfo("Object Detection Node Initialized.")

    def image_callback(self, msg):
        # Convert image message to numpy format
        img_array = ros_numpy.numpify(msg)
        img_array = cv2.cvtColor(img_array, cv2.COLOR_BGR2RGB)

        # Run object detection
        detect_res = self.model(img_array, verbose=False)
        # detect_res[0].show()
        annotated_img = detect_res[0].plot()  
        cv2.imshow("Detections", annotated_img)
        cv2.waitKey(1)  # small delay to update window

        # If there is object detected, publish the detection result
        if len(detect_res[0].boxes) > 0:
            detection_array = Detection2DArray()
            detection_array.header = Header()
            detection_array.header.stamp = rospy.Time.now()
            detection_array.header.frame_id = "camera_frame"

            for detect_box in detect_res[0].boxes:
                det = Detection2D()
                det.header = detection_array.header

                # Bounding box result
                xywh = detect_box.xywh.squeeze().tolist()
                bbox = BoundingBox2D()
                bbox.center.x = xywh[0]
                bbox.center.y = xywh[1]
                bbox.size_x = xywh[2]
                bbox.size_y = xywh[3]
                det.bbox = bbox

                # Classification result 
                cls = int(detect_box.cls.squeeze())
                conf = float(detect_box.conf.squeeze())
                hypothesis = ObjectHypothesisWithPose()
                hypothesis.id = cls
                hypothesis.score = conf     
                det.results.append(hypothesis)

                detection_array.detections.append(det)

            # Publish
            self.pub_detection.publish(detection_array)

if __name__ == "__main__":
    try:
        node = ObjectDetector()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
