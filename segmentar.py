from ultralytics import YOLO
import cv2
import numpy as np


model = YOLO("yolo11n-seg.pt")

results = model.predict(source="./vaca2.jpg", save=True, conf=0.5)

for result in results:

    img = result.orig_img

    if result.masks is None:
        continue

    mask_combined = np.zeros(img.shape[:2], dtype=np.uint8)


    masks = result.masks
    print(f"Se detectaron {len(masks)} objetos segmentados.")

    for i, mask in enumerate(result.masks.data):
        # Convertimos la máscara de la GPU/Tensor a un array de numpy
        mask_np = mask.cpu().numpy()
        
        # Redimensionamos la máscara al tamaño original de la foto
        mask_resized = cv2.resize(mask_np, (img.shape[1], img.shape[0]))
        
        # La sumamos a nuestra máscara combinada (255 es blanco)
        mask_combined[mask_resized > 0] = 255

    # Aplicamos la máscara: donde es blanco queda la imagen, donde es negro queda negro
    isolated_object = cv2.bitwise_and(img, img, mask=mask_combined)

    # Mostramos los resultados
    cv2.imshow("Mascara Binaria", mask_combined)
    cv2.imshow("Objeto Recortado", isolated_object)

    cv2.waitKey(0)

cv2.destroyAllWindows()


# ... (suponiendo que ya tenés la 'mask_combined' del código anterior)

# 1. Definir tu escala (CAMBIA ESTO según tu referencia)
# Ejemplo: si 100 píxeles equivalen a 50 cm -> escala = 0.5
pixels_per_cm = 5.0 # Supongamos que 10 px = 1 cm
escala = 1 / pixels_per_cm 

# 2. Calcular Área Dorsal (en píxeles y luego cm²)
area_px = np.sum(mask_combined > 0)
area_cm2 = area_px * (escala ** 2)

# 3. Calcular Longitud y Ancho (Usando el rectángulo mínimo)
# Buscamos los contornos de la máscara
contours, _ = cv2.findContours(mask_combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

if contours:
    # Tomamos el contorno más grande (la vaca)
    cnt = max(contours, key=cv2.contourArea)
    
    # x, y son coordenadas; w, h son ancho y alto en píxeles
    x, y, w, h = cv2.boundingRect(cnt)
    
    ancho_cm = w * escala
    largo_cm = h * escala

    print(f"--- Mediciones Estimadas ---")
    print(f"Área Dorsal: {area_cm2:.2f} cm²")
    print(f"Largo: {largo_cm:.2f} cm")
    print(f"Ancho: {ancho_cm:.2f} cm")