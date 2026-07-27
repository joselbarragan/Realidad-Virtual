import cv2
import numpy as np
import trimesh
import tkinter as tk
from tkinter import filedialog
import urllib.request
import os

def obtener_clasificador_rostro():
    """Descarga el clasificador Haar Cascade automáticamente si no existe localmente"""
    xml_name = "haarcascade_frontalface_default.xml"
    
    if not os.path.exists(xml_name):
        print("Descargando clasificador de rostro para OpenCV...")
        url = "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml"
        try:
            urllib.request.urlretrieve(url, xml_name)
            print("¡Descarga completada!")
        except Exception as e:
            print(f"Error al descargar el archivo XML: {e}")
            
    return cv2.CascadeClassifier(xml_name)

def seleccionar_modelo_cad():
    """Abre un explorador de archivos para seleccionar un modelo STL u OBJ"""
    root = tk.Tk()
    root.withdraw()
    file_path = filedialog.askopenfilename(
        title="Selecciona el archivo CAD 3D",
        filetypes=[("Archivos 3D", "*.stl *.obj")]
    )
    return file_path

def main():
    # --- PASO 5: Cargar Modelo CAD ---
    print("Selecciona tu archivo CAD (.stl u .obj)...")
    path_cad = seleccionar_modelo_cad()
    
    if path_cad:
        mesh = trimesh.load(path_cad)
        print(f"Modelo cargado desde: {path_cad}")
    else:
        print("No se seleccionó archivo. Usando cubo 3D por defecto...")
        mesh = trimesh.creation.box(extents=(100, 100, 100))

    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.dump(concatenate=True)
    
    vertices = np.ascontiguousarray(mesh.vertices, dtype=np.float32)
    faces = mesh.faces

    # Escalar el modelo 3D
    max_dim = np.max(np.ptp(vertices, axis=0))
    if max_dim > 0:
        vertices = (vertices / max_dim) * 120.0

    # --- PASO 2: Captura de Video ---
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    # Cargar clasificador de rostro resistente a fallos de ruta
    face_cascade = obtener_clasificador_rostro()

    print("\n>>> Control de cabeza listo. Presiona 'q' en la ventana de la cámara para salir.")

    # Puntos 3D del modelo facial de referencia
    model_points = np.array([
        (0.0, 0.0, 0.0),             # Nariz
        (0.0, -330.0, -65.0),        # Barbilla
        (-225.0, 170.0, -135.0),     # Ojo Izq
        (225.0, 170.0, -135.0),      # Ojo Der
        (-150.0, -150.0, -125.0),    # Boca Izq
        (150.0, -150.0, -125.0)      # Boca Der
    ], dtype="double")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1) # Vista espejo
        h, w, _ = frame.shape
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detectar rostros
        faces_detected = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(100, 100))

        for (x, y, fw, fh) in faces_detected:
            # Puntos 2D aproximados dentro del cuadro delimitador del rostro
            image_points = np.array([
                (x + fw * 0.50, y + fh * 0.55),  # Nariz
                (x + fw * 0.50, y + fh * 0.90),  # Barbilla
                (x + fw * 0.30, y + fh * 0.35),  # Ojo Izq
                (x + fw * 0.70, y + fh * 0.35),  # Ojo Der
                (x + fw * 0.35, y + fh * 0.75),  # Boca Izq
                (x + fw * 0.65, y + fh * 0.75)   # Boca Der
            ], dtype="double")

            # --- PASO 4: Estimación de Movimiento ---
            focal_length = w
            center = (w / 2, h / 2)
            camera_matrix = np.array([
                [focal_length, 0, center[0]],
                [0, focal_length, center[1]],
                [0, 0, 1]
            ], dtype="double")

            dist_coeffs = np.zeros((4, 1))

            success, rotation_vector, translation_vector = cv2.solvePnP(
                model_points, image_points, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
            )

            if success:
                # --- PASO 6: Transformación y Proyección del Modelo CAD ---
                t_offset = translation_vector.copy()
                t_offset[1] -= 120 # Desplazamiento sobre la cabeza

                points_2d, _ = cv2.projectPoints(
                    vertices, rotation_vector, t_offset, camera_matrix, dist_coeffs
                )
                points_2d = points_2d.reshape(-1, 2).astype(int)

                # Renderizar aristas en pantalla
                for face in faces[::2]:
                    pts = points_2d[face]
                    if np.all(pts >= 0) and np.all(pts[:, 0] < w) and np.all(pts[:, 1] < h):
                        cv2.polylines(frame, [pts], isClosed=True, color=(0, 255, 0), thickness=1)

        cv2.imshow("Laboratorio - Head Tracking & CAD 3D", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()