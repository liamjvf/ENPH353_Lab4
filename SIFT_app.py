#!/usr/bin/env python3

from PyQt5 import QtCore, QtGui, QtWidgets
from python_qt_binding import loadUi

import cv2
import numpy as np
import sys

class My_App(QtWidgets.QMainWindow):

	def __init__(self):
		super(My_App, self).__init__()
		loadUi("./SIFT_app.ui", self)

		self._cam_id = 0
		self._cam_fps = 2
		self._is_cam_enabled = False
		self._is_template_loaded = False

		self.browse_button.clicked.connect(self.SLOT_browse_button)
		self.toggle_cam_button.clicked.connect(self.SLOT_toggle_camera)

		self._camera_device = cv2.VideoCapture(self._cam_id)
		self._camera_device.set(3, 320)
		self._camera_device.set(4, 240)

		# Timer used to trigger the camera
		self._timer = QtCore.QTimer(self)
		self._timer.timeout.connect(self.SLOT_query_camera)
		self._timer.setInterval(int(1000 / self._cam_fps))

		self.sift = cv2.SIFT_create()

		FLANN_INDEX = 1
		index_params = dict(algorithm = FLANN_INDEX, trees = 5)
		search_params = dict(checks = 50)
		self.flann = cv2.FlannBasedMatcher(index_params, search_params)

		self.template_kp = None
		self.template_desc = None
		self.template_shape = None
	
	def SLOT_browse_button(self):
		print("browse button")
		dlg = QtWidgets.QFileDialog()
		dlg.setFileMode(QtWidgets.QFileDialog.ExistingFile)
		
		if dlg.exec_():
			self.template_path = dlg.selectedFiles()[0]

			template_img = cv2.imread(self.template_path)
			template_gray = cv2.cvtColor(template_img, cv2.COLOR_BGR2GRAY)

			MAX_TEMPLATE_DIM = 150
			h, w = template_gray.shape[:2]
			scale = MAX_TEMPLATE_DIM / max(h, w)
			if scale < 1.0:
				template_gray = cv2.resize(template_gray, (int(w*scale), int(h*scale)))
				template_img = cv2.resize(template_img, (int(w*scale), int(h*scale)))


			self.template_shape = template_gray.shape
			self.template_kp, self.template_desc = self.sift.detectAndCompute(template_gray, None)

			self._is_template_loaded = True

			pixmap = QtGui.QPixmap(self.template_path)
			self.template_label.setPixmap(pixmap)

			print("Loaded template image file: " + self.template_path)

	def convert_cv_to_pixmap(self, cv_img):
		cv_img = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
		height, width, channel = cv_img.shape
		bytesPerLine = channel * width
		q_img = QtGui.QImage(cv_img.data, width, height, 
					 bytesPerLine, QtGui.QImage.Format_RGB888)
		return QtGui.QPixmap.fromImage(q_img)

	def SLOT_query_camera(self):
		ret, frame = self._camera_device.read()
		#TODO run SIFT on the captured frame

		if not ret:
			return
		
		if self._is_template_loaded:
			frame = self.run_sift_tracking(frame)

		pixmap = self.convert_cv_to_pixmap(frame)
		self.live_image_label.setPixmap(pixmap)

	def SLOT_toggle_camera(self):
		if self._is_cam_enabled:
			self._timer.stop()
			self._is_cam_enabled = False
			self.toggle_cam_button.setText("&Enable camera")
		else:
			self._timer.start()
			self._is_cam_enabled = True
			self.toggle_cam_button.setText("&Disable camera")

	def run_sift_tracking(self, frame):
		gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
		kp_frame, desc_frame = self.sift.detectAndCompute(gray, None)

		if desc_frame is None:
			return frame
		matches = self.flann.knnMatch(self.template_desc, desc_frame, k=2)

		good = []
		for m, n in matches:
			if m.distance < 0.7 * n.distance:
				good.append(m)
		
		if len(good) >= 10:
			src_pts = np.float32([self.template_kp[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
			dst_pts = np.float32([kp_frame[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

			H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
			if H is not None:
				h, w = self.template_shape
				box = np.float32([[0, 0], [0, h], [w, h], [w, 0]]).reshape(-1, 1, 2)
				projected_box = cv2.perspectiveTransform(box, H)
				cv2.polylines(frame, [np.int32(projected_box)], True, (0, 255, 0), 3)
				return frame

		template_img = cv2.imread(self.template_path)
		template_img = cv2.resize(template_img, (self.template_shape[1], self.template_shape[0]))

		template_draw = template_img.copy()
		for kp in self.template_kp:
			x, y = map(int, kp.pt)
			cv2.circle(template_draw, (x, y), 4, (0, 0, 255), -1)

		frame_draw = frame.copy()
		for kp in kp_frame:
			x, y = map(int, kp.pt)
			cv2.circle(frame_draw, (x, y), 4, (0, 255, 0), -1)

		combined = np.zeros((max(template_draw.shape[0], frame_draw.shape[0]),
							template_draw.shape[1] + frame_draw.shape[1], 3), dtype=np.uint8)

		combined[0:template_draw.shape[0], 0:template_draw.shape[1]] = template_draw
		combined[0:frame_draw.shape[0], template_draw.shape[1]:] = frame_draw

		for m in good:
			pt1 = tuple(map(int, self.template_kp[m.queryIdx].pt))
			pt2 = tuple(map(int, kp_frame[m.trainIdx].pt))
			pt2_offset = (pt2[0] + self.template_shape[1], pt2[1])
			cv2.line(combined, pt1, pt2_offset, (255, 0, 0), 1)

		h, w = combined.shape[:2]
		scale = min(320 / w, 240 / h)
		new_w, new_h = int(w * scale), int(h * scale)
		combined_resized = cv2.resize(combined, (new_w, new_h))

		return combined_resized

if __name__ == "__main__":
	app = QtWidgets.QApplication(sys.argv)
	myApp = My_App()
	myApp.show()
	sys.exit(app.exec_())
