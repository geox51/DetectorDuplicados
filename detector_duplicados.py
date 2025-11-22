import os
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from sklearn.metrics.pairwise import cosine_similarity
import pickle
from collections import defaultdict
import json
import time
from datetime import datetime
"""
21/11/2025
v1.0 - Gonzalo : Extrae feature con resnet50, genera un archivo pkl con las features, busca duplicados en base a una imagen de un conjunto de propiedad (1), 
si encuentra una igual en la propiedad (2) a comparar, termina con ella y sigue con la siguiente propiedad (3) sino sigue buscando en el conjunto (de la propiedad 2) hasta completarlo 
finalmente genera un json con los resultados"""
class DetectorDuplicados:
    def __init__(self):
        self.modelo = ResNet50(weights='imagenet', include_top=False, pooling='avg') #Tendriamos que jugar con estos valores
        self.embeddings = {}
        self.imagenes_propiedades = defaultdict(list)
        
    def extraer_features(self, image_path):
        """Extrae características de las imagenes"""
        try:
            img = Image.open(image_path).convert('RGB')
            img = img.resize((224, 224))
            img_array = np.array(img)
            img_array = np.expand_dims(img_array, axis=0)
            img_array = preprocess_input(img_array)
            
            features = self.modelo.predict(img_array, verbose=0)
            return features.flatten()
        except Exception as e:
            print(f"Error procesando {image_path}: {e}")
            return None
    
    def parsear_nombre_archivo(self, filename):
        """Extrae id de la propiedad y el correlativo del nombre del archivo"""
        nombre = os.path.splitext(filename)[0]
        partes = nombre.split('_')
        if len(partes) >= 2:
            return partes[0], int(partes[1])
        return None, None
    
    def procesar_imagenes(self, images_dir):
        """Procesa todas las imágenes y extrae embeddings"""
        inicio = time.time()
        print(f"Inicio: {datetime.now().strftime('%H:%M:%S')}")
        print("Procesando imágenes")
        files = [f for f in os.listdir(images_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp'))]
        
        for i, filename in enumerate(files):
            if i % 1000 == 0:
                print(f"Procesado {i}/{len(files)} imágenes")
                
            id_propiedad, correlativo = self.parsear_nombre_archivo(filename)
            if id_propiedad is None:
                continue
                
            image_path = os.path.join(images_dir, filename)
            features = self.extraer_features(image_path)
            
            if features is not None:
                self.embeddings[filename] = features
                self.imagenes_propiedades[id_propiedad].append((correlativo, filename))
        
        # Ordenar imágenes por correlativo
        for prop_id in self.imagenes_propiedades:
            self.imagenes_propiedades[prop_id].sort(key=lambda x: x[0])
            self.imagenes_propiedades[prop_id] = [img for _, img in self.imagenes_propiedades[prop_id]]
        
        fin = time.time()
        duracion = fin - inicio
        print(f"Fin: {datetime.now().strftime('%H:%M:%S')}")
        print(f"Procesamiento completado: {len(self.embeddings)} imágenes")
        print(f"Propiedades únicas: {len(self.imagenes_propiedades)}")
        print(f"Tiempo total: {duracion:.2f} segundos")
    
    def encontrar_duplicados(self, threshold=0.95):
        """Encuentra duplicados entre diferentes propiedades"""
        inicio = time.time()
        print(f"Inicio búsqueda: {datetime.now().strftime('%H:%M:%S')}")
        
        duplicados = []
        propiedades_duplicadas = set()
        property_ids = list(self.imagenes_propiedades.keys())


        print("Buscando duplicados entre propiedades")

        for i in range(len(property_ids)):
            prop1 = property_ids[i]
            if prop1 in propiedades_duplicadas:
                continue
            
            if i % 100 == 0:
                progreso = (i / len(property_ids)) * 100
                print(f"Progreso: {progreso:.1f}% (propiedad {i}/{len(property_ids)})")

            for j in range(i + 1, len(property_ids)):
                prop2 = property_ids[j]
                if prop2 in propiedades_duplicadas:
                    continue

                # Usar imagen _0 de prop1 (primera en lista ordenada)
                if self.imagenes_propiedades[prop1]:
                    img1 = self.imagenes_propiedades[prop1][0]
                    
                    encontrado = False
                    for img2 in self.imagenes_propiedades[prop2]:
                        if img1 in self.embeddings and img2 in self.embeddings:
                            similitud = cosine_similarity(
                                [self.embeddings[img1]],
                                [self.embeddings[img2]]
                            )[0][0]

                            if similitud > threshold:
                                duplicados.append({
                                    'propiedad1_id': prop1,
                                    'propiedad2_id': prop2,
                                    'imagen1': img1,
                                    'imagen2': img2,
                                    'similitud': float(similitud)
                                })
                                propiedades_duplicadas.add(prop2)
                                encontrado = True
                                break
                    
                    if encontrado:
                        break

        fin = time.time()
        duracion = fin - inicio
        print(f"Fin búsqueda: {datetime.now().strftime('%H:%M:%S')}")
        print(f"Tiempo búsqueda: {duracion:.2f} segundos")
        return duplicados
    
    def guardar_modelo(self, filepath):
        """Guarda embeddings y mapeo de propiedades"""
        data = {
            'embeddings': self.embeddings,
            'imagenes_propiedades': dict(self.imagenes_propiedades)
        }
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
    
    def cargar_modelo(self, filepath):
        """Carga embeddings y mapeo de propiedades"""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        self.embeddings = data['embeddings']
        self.imagenes_propiedades = defaultdict(list, data.get('imagenes_propiedades', {}))


def main(solo_buscar=False, threshold=0.95, model_file="modelo_duplicados.pkl"):
    detector = DetectorDuplicados()
    images_dir = "/Users/gonzalorojas/PycharmProjects/ProyectoIA/downloaded_images"
    
    if solo_buscar:
        # Solo cargar modelo y buscar duplicados
        print("Cargando modelo existente")
        detector.cargar_modelo(model_file)
    else:
        # Ejecuta todo
        detector.procesar_imagenes(images_dir)
        detector.guardar_modelo(model_file)
    
    # Encontrar duplicados
    duplicados = detector.encontrar_duplicados(threshold=threshold)
    
    # Guardar resultados
    with open("reporte_duplicados.json", "w") as f:
        json.dump(duplicados, f, indent=2)
    
    print(f"Encontrados {len(duplicados)} pares de duplicados")
    print("Resultados guardados en reporte_duplicados.json")

if __name__ == "__main__":
    solo_buscar = False # True: solo buscar duplicados, False: ejecuta todos los métodos
    threshold = 0.95 #hay que jugar con este valor
    
    main(solo_buscar=solo_buscar, threshold=threshold)