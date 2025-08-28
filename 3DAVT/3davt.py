import sys
import os
import base64
import numpy as np
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QFileDialog, QOpenGLWidget, QVBoxLayout, QWidget,
    QPushButton, QHBoxLayout, QLabel, QComboBox
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from OpenGL.GL import *
from OpenGL.GLU import *
from pygltflib import GLTF2
import serial
import serial.tools.list_ports
import threading
import time


def compute_smooth_normals(positions, indices):
    """Compute smooth vertex normals if not present."""
    normals = np.zeros_like(positions, dtype=np.float32)
    if indices is None:
        for i in range(0, len(positions), 3):
            v0 = positions[i]
            v1 = positions[i + 1]
            v2 = positions[i + 2]
            normal = np.cross(v1 - v0, v2 - v0)
            normal /= np.linalg.norm(normal) if np.linalg.norm(normal) > 0 else 1
            normals[i] += normal
            normals[i + 1] += normal
            normals[i + 2] += normal
    else:
        for i in range(0, len(indices), 3):
            idx0, idx1, idx2 = indices[i], indices[i + 1], indices[i + 2]
            v0 = positions[idx0]
            v1 = positions[idx1]
            v2 = positions[idx2]
            normal = np.cross(v1 - v0, v2 - v0)
            norm_len = np.linalg.norm(normal)
            if norm_len > 0:
                normal /= norm_len
            normals[idx0] += normal
            normals[idx1] += normal
            normals[idx2] += normal
    norms = np.linalg.norm(normals, axis=1)
    norms[norms == 0] = 1
    normals /= norms[:, np.newaxis]
    return normals


class SerialThread(QThread):  # $$$
    angles_received = pyqtSignal(float, float, float)

    def __init__(self, port, baudrate=115200):
        super().__init__()
        self.port = port
        self.baudrate = baudrate
        self.running = True

    def run(self):
        try:
            with serial.Serial(self.port, self.baudrate, timeout=1) as ser:
                buffer = ""
                while self.running:
                    if ser.in_waiting:
                        data = ser.read(ser.in_waiting).decode(errors='ignore')
                        buffer += data
                        while '$' in buffer and '#' in buffer:
                            start = buffer.find('$')
                            end = buffer.find('#', start)
                            if end == -1:
                                break
                            packet = buffer[start + 1:end]
                            buffer = buffer[end + 1:]
                            parts = packet.split(',')
                            if len(parts) == 3:
                                try:
                                    x = float(parts[0])
                                    y = float(parts[1])
                                    z = float(parts[2])
                                    self.angles_received.emit(x, y, z)
                                except ValueError:
                                    pass
                    time.sleep(0.01)
        except Exception as e:
            print(f"Serial error: {e}")

    def stop(self):
        self.running = False
        self.wait()


class GLTFViewer(QOpenGLWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.angle_x = 0
        self.angle_y = 0
        self.angle_z = 0  # $$$
        self.zoom = -15.0
        self.last_pos = None
        self.meshes = []
        self.serial_thread = None
        self.angle_label = None  # $$$

    def set_angle_label(self, label):  # $$$
        self.angle_label = label

    def start_serial_connection(self, port):  # $$$
        if self.serial_thread:
            self.serial_thread.stop()
        self.serial_thread = SerialThread(port)
        self.serial_thread.angles_received.connect(self.update_angles)
        self.serial_thread.start()

    def update_angles(self, x, y, z):  # $$$
        self.angle_x = x
        self.angle_y = y
        self.angle_z = z
        if self.angle_label:
            self.angle_label.setText(f"X: {x:.1f}°   Y: {y:.1f}°   Z: {z:.1f}°")
        self.update()

    # ... rest of GLTFViewer code unchanged ...
    # Continuing GLTFViewer class from Part 1

    def load_gltf(self, filepath):
        try:
            gltf = GLTF2().load(filepath)
            self.meshes.clear()
            base_path = os.path.dirname(filepath)

            buffers_data = []
            for buffer in gltf.buffers:
                if buffer.uri is None:
                    data = gltf.binary_blob()
                elif buffer.uri.startswith("data:"):
                    encoded = buffer.uri.split(",")[1]
                    data = base64.b64decode(encoded)
                else:
                    with open(os.path.join(base_path, buffer.uri), "rb") as f:
                        data = f.read()
                buffers_data.append(data)

            all_positions = []

            for mesh in gltf.meshes:
                for primitive in mesh.primitives:
                    attrs = primitive.attributes
                    pos_idx = getattr(attrs, "POSITION", None)
                    norm_idx = getattr(attrs, "NORMAL", None)
                    indices_idx = primitive.indices

                    if pos_idx is None:
                        continue

                    pos_accessor = gltf.accessors[pos_idx]
                    pos_view = gltf.bufferViews[pos_accessor.bufferView]
                    pos_buffer = buffers_data[pos_view.buffer]
                    pos_offset = (pos_view.byteOffset or 0) + (pos_accessor.byteOffset or 0)
                    pos_count = pos_accessor.count

                    positions = np.frombuffer(
                        pos_buffer,
                        dtype=np.float32,
                        count=pos_count * 3,
                        offset=pos_offset
                    ).reshape((pos_count, 3))

                    indices = None
                    if indices_idx is not None:
                        idx_accessor = gltf.accessors[indices_idx]
                        idx_view = gltf.bufferViews[idx_accessor.bufferView]
                        idx_buffer = buffers_data[idx_view.buffer]
                        idx_offset = (idx_view.byteOffset or 0) + (idx_accessor.byteOffset or 0)
                        idx_count = idx_accessor.count

                        if idx_accessor.componentType == 5123:
                            dtype = np.uint16
                        elif idx_accessor.componentType == 5125:
                            dtype = np.uint32
                        elif idx_accessor.componentType == 5121:
                            dtype = np.uint8
                        else:
                            dtype = np.uint16

                        indices = np.frombuffer(
                            idx_buffer,
                            dtype=dtype,
                            count=idx_count,
                            offset=idx_offset
                        )

                    if norm_idx is not None:
                        norm_accessor = gltf.accessors[norm_idx]
                        norm_view = gltf.bufferViews[norm_accessor.bufferView]
                        norm_buffer = buffers_data[norm_view.buffer]
                        norm_offset = (norm_view.byteOffset or 0) + (norm_accessor.byteOffset or 0)
                        norm_count = norm_accessor.count

                        normals = np.frombuffer(
                            norm_buffer,
                            dtype=np.float32,
                            count=norm_count * 3,
                            offset=norm_offset
                        ).reshape((norm_count, 3))
                    else:
                        normals = compute_smooth_normals(positions, indices)

                    all_positions.append(positions)
                    self.meshes.append([positions, normals, indices])

            if all_positions:
                all_pos_concat = np.concatenate(all_positions, axis=0)
                center = np.mean(all_pos_concat, axis=0)
                for i in range(len(self.meshes)):
                    self.meshes[i][0] -= center

            self.update()

        except Exception as e:
            print(f"Failed to load GLTF: {e}")

    def initializeGL(self):
        glClearColor(0.1, 0.1, 0.1, 1.0)
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_LIGHTING)
        glEnable(GL_LIGHT0)
        glEnable(GL_COLOR_MATERIAL)
        glEnable(GL_NORMALIZE)
        glShadeModel(GL_SMOOTH)

        glLightfv(GL_LIGHT0, GL_POSITION, [0, 0, 10, 1])
        glLightfv(GL_LIGHT0, GL_AMBIENT, [0.3, 0.3, 0.3, 1.0])
        glLightfv(GL_LIGHT0, GL_DIFFUSE, [1.0, 1.0, 1.0, 1.0])
        glLightfv(GL_LIGHT0, GL_SPECULAR, [1.0, 1.0, 1.0, 1.0])

        glMaterialfv(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE, [0.8, 0.8, 0.8, 1.0])
        glMaterialfv(GL_FRONT_AND_BACK, GL_SPECULAR, [1, 1, 1, 1])
        glMaterialf(GL_FRONT_AND_BACK, GL_SHININESS, 50)

    def resizeGL(self, w, h):
        glViewport(0, 0, w, h)
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        gluPerspective(45, w / h if h != 0 else 1, 0.1, 1000.0)
        glMatrixMode(GL_MODELVIEW)

    def paintGL(self):
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        glLoadIdentity()

        glTranslatef(0, 0, self.zoom)
        glRotatef(self.angle_x, 1, 0, 0)
        glRotatef(self.angle_y, 0, 1, 0)
        glRotatef(self.angle_z, 0, 0, 1)  # $$$

        # Draw constant axes lines (do NOT rotate axes themselves)
        glPushMatrix()
        glLoadIdentity()
        glLineWidth(2.0)
        axis_length = 1000.0
        glBegin(GL_LINES)
        # X axis - red
        glColor3f(1, 0, 0)
        glVertex3f(-axis_length, 0, 0)
        glVertex3f(axis_length, 0, 0)
        # Y axis - green
        glColor3f(0, 1, 0)
        glVertex3f(0, -axis_length, 0)
        glVertex3f(0, axis_length, 0)
        # Z axis - blue
        glColor3f(0, 0, 1)
        glVertex3f(0, 0, -axis_length)
        glVertex3f(0, 0, axis_length)
        glEnd()
        glPopMatrix()

        glColor3f(0.8, 0.8, 0.8)

        for positions, normals, indices in self.meshes:
            glBegin(GL_TRIANGLES)
            if indices is None:
                for v, n in zip(positions, normals):
                    glNormal3fv(n)
                    glVertex3fv(v)
            else:
                for idx in indices:
                    glNormal3fv(normals[idx])
                    glVertex3fv(positions[idx])
            glEnd()

    def mousePressEvent(self, event):
        self.last_pos = event.pos()

    def mouseMoveEvent(self, event):
        if self.last_pos is not None:
            dx = event.x() - self.last_pos.x()
            dy = event.y() - self.last_pos.y()
            self.angle_x += dy
            self.angle_y += dx
            self.last_pos = event.pos()
            self.update()

    def wheelEvent(self, event):
        delta = event.angleDelta().y() / 120
        self.zoom += delta * 0.5
        self.zoom = min(max(self.zoom, -2000.0), -1.0)
        self.update()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("3D glTF/GLB Viewer with Infinite Axes")
        self.resize(1000, 700)

        central_widget = QWidget()
        main_layout = QVBoxLayout()
        central_widget.setLayout(main_layout)

        # Viewer widget
        self.viewer = GLTFViewer()
        # Set stretch to 8 for viewer (80%)
        main_layout.addWidget(self.viewer, stretch=8)

        # Bottom controls container
        bottom_widget = QWidget()
        bottom_layout = QHBoxLayout()
        bottom_widget.setLayout(bottom_layout)

        # Load button
        self.load_button = QPushButton("Load glTF/GLB File")
        self.load_button.clicked.connect(self.load_file)
        bottom_layout.addWidget(self.load_button)

        # Serial port selector
        self.port_combo = QComboBox()
        self.refresh_ports()
        bottom_layout.addWidget(self.port_combo)

        # Connect serial button
        self.connect_button = QPushButton("Connect Serial")
        self.connect_button.clicked.connect(self.connect_serial)
        bottom_layout.addWidget(self.connect_button)

        # Spacer to push label to right
        bottom_layout.addStretch()

        # Angle display label $$$
        self.angle_label = QLabel("X: 0.0°   Y: 0.0°   Z: 0.0°")
        bottom_layout.addWidget(self.angle_label)

        # Add bottom controls widget with stretch 2 (20%)
        main_layout.addWidget(bottom_widget, stretch=2)

        self.setCentralWidget(central_widget)

        self.viewer.set_angle_label(self.angle_label)  # Link label to viewer $$$

    def refresh_ports(self):
        self.port_combo.clear()
        ports = serial.tools.list_ports.comports()
        for port in ports:
            self.port_combo.addItem(port.device)

    def load_file(self):
        file_name, _ = QFileDialog.getOpenFileName(
            self, "Open glTF or GLB File", "", "glTF Files (*.gltf *.glb)"
        )
        if file_name:
            self.viewer.load_gltf(file_name)

    def connect_serial(self):
        port = self.port_combo.currentText()
        if port:
            self.viewer.start_serial_connection(port)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
