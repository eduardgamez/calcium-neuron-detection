# Detección de neuronas en vídeos de imagen de calcio

**Memoria de diseño.** Fundamentos de Análisis de Imágenes, curso 2026-2027.
**Integrantes:** Eduard Gámez y Javier Riscos.

## 1. Problema

En la microscopía de dos fotones con indicadores de calcio, cada neurona se ilumina brevemente cuando se activa. El resultado es un vídeo largo y ruidoso en el que cientos de neuronas parpadean sobre un fondo de iluminación irregular, con dendritas y axones que también emiten señal.

El objetivo es construir un sistema que, a partir de uno de estos vídeos, **localice cada neurona** (su región en la imagen) y **extraiga su curva de actividad** a lo largo del tiempo. El sistema combinará visión por computador clásica, para proponer regiones candidatas, con aprendizaje automático, para decidir cuáles son neuronas.

Las principales dificultades son el ruido de cada fotograma, el fondo no uniforme, las neuronas pegadas entre sí, las neuronas que casi no se activan y las estructuras que no son neuronas pero se activan igual.

## 2. Datos de entrada

Se usarán vídeos públicos del reto **Neurofinder**, grabados con microscopía de dos fotones en corteza de ratón. Cada vídeo es una secuencia de miles de fotogramas TIFF en escala de grises y viene acompañado de las neuronas anotadas por expertos, como listas de coordenadas de píxeles.

Los vídeos tendrán tres papeles distintos:

- **Desarrollo:** un vídeo de una serie, con el que se explorarán los datos y se ajustarán todos los parámetros y modelos.
- **Evaluación:** otro vídeo de la misma serie, no usado para ajustar nada, que dará la medida final.
- **Generalización:** un vídeo de otro laboratorio, con otras condiciones de grabación, para comprobar si el sistema funciona sin reajustarlo.

Las anotaciones pueden estar incompletas (neuronas visibles sin anotar), así que la precisión medida será una cota inferior de la real.

## 3. Solución propuesta

El sistema seguirá estos pasos:

1. **Carga del vídeo.** Los fotogramas se leerán como un array (tiempo, alto, ancho) en coma flotante y se guardarán en un fichero binario para que las lecturas siguientes sean rápidas.
2. **Imágenes resumen.** El vídeo se condensará en imágenes estáticas: la **media** temporal (brillo de base de cada píxel), el **máximo** y la **correlación local**, la correlación media de la serie temporal de cada píxel con la de sus 8 vecinos. La correlación destaca los píxeles que se encienden a la vez, es decir, las neuronas activas, y atenúa el fondo estático.
3. **Preprocesado.** Sobre cada imagen resumen se aplicará un filtro gaussiano para quitar el grano y una transformación **top-hat**: se estimará el fondo con una apertura morfológica con un disco mayor que cualquier neurona y se restará a la imagen suavizada.
4. **Máscara de candidatas.** Se umbralizará la correlación preprocesada con un umbral robusto (mediana más k veces la desviación absoluta mediana), ya que casi toda la imagen es fondo. Después se limpiará con apertura, cierre y relleno de agujeros pequeños, para que las neuronas con forma de anillo queden como discos.
5. **Detección de centros.** Se buscarán manchas del tamaño de una neurona con la **Laplaciana de Gaussiana** y sus máximos locales, tanto en la correlación como en la media preprocesada. La media aporta las neuronas que apenas parpadean. Los picos de ambas se unirán, descartando los que estén demasiado cerca de uno ya encontrado.
6. **Separación de neuronas.** Con los centros como marcadores, un **watershed** sobre la correlación dividirá la máscara en una región por neurona. Cada región tendrá un tamaño mínimo y uno máximo, ligados al tamaño de una neurona, y se descartarán las regiones demasiado pequeñas.
7. **Etiquetado de candidatas.** Para entrenar, cada candidata se emparejará uno a uno con las neuronas anotadas mediante el algoritmo húngaro sobre la distancia entre centros. Las candidatas emparejadas serán neuronas y el resto, incluidos los duplicados, no neuronas.
8. **Descriptores.** De cada candidata se medirán su forma (área, circularidad, excentricidad, solidez) y su intensidad (correlación media y máxima, brillo medio en la imagen media).
9. **Clasificación con descriptores.** Se entrenarán una **SVM** con núcleo RBF y un **Random Forest** sobre los descriptores estandarizados. Las clases estarán desequilibradas, por lo que se ponderarán las clases durante el entrenamiento, y los hiperparámetros se elegirán por validación cruzada.
10. **Clasificación con CNN.** Como alternativa, una red convolucional pequeña en **PyTorch** clasificará recortes cuadrados centrados en cada candidata, con la correlación y la media como dos canales. Se aumentarán los datos con rotaciones y volteos, ya que la clase de una neurona no depende de su orientación.
11. **Curvas de actividad.** Para cada neurona aceptada se calculará la fluorescencia media de su región en cada fotograma, F(t), y se normalizará como **ΔF/F = (F − F₀) / F₀**, donde F₀ es una línea base estimada con un percentil bajo en una ventana móvil.
12. **Evaluación.** Las regiones finales se compararán con las anotaciones del vídeo de evaluación y del de generalización (sección 5).

## 4. Técnicas

| Etapa | Técnicas | Librerías |
|---|---|---|
| Carga | Lectura de TIFF, caché en binario | tifffile, NumPy |
| Imágenes resumen | Media, máximo, correlación local con 8 vecinos | NumPy, OpenCV |
| Preprocesado | Filtro gaussiano, apertura morfológica, top-hat | OpenCV |
| Máscara | Umbral robusto (mediana + MAD), apertura, cierre, relleno de agujeros | scikit-image, NumPy |
| Detección de centros | Laplaciana de Gaussiana, máximos locales, búsqueda de vecinos con k-d tree | SciPy, scikit-image |
| Separación | Transformada de distancia, watershed con marcadores | SciPy, scikit-image |
| Etiquetado | Emparejamiento uno a uno (algoritmo húngaro) | SciPy |
| Descriptores | Propiedades de regiones: área, perímetro, excentricidad, solidez, intensidades | scikit-image |
| Clasificación clásica | SVM (RBF), Random Forest, estandarización, validación cruzada | scikit-learn |
| Clasificación profunda | CNN sobre recortes de 2 canales, aumento de datos, pérdida ponderada | PyTorch |
| Actividad | Fluorescencia media por región, línea base por percentil móvil, ΔF/F | NumPy, SciPy |
| Evaluación y figuras | Precisión, recall, F1, matriz de confusión | scikit-learn, Matplotlib |

## 5. Evaluación

**Criterio de acierto.** Una neurona detectada será un acierto si su centro está a menos de 5 píxeles (menos que el radio de una neurona típica) del centro de una neurona anotada. El emparejamiento será uno a uno, con el algoritmo húngaro, para que dos detecciones de la misma neurona no cuenten dos veces.

**Métricas.**

- **Precisión:** fracción de neuronas detectadas que son correctas.
- **Recall:** fracción de neuronas anotadas que se detectan.
- **F1:** media armónica de las dos, como medida única para comparar métodos.
- **Matriz de confusión** de cada clasificador sobre las candidatas (neurona / no neurona), para ver qué tipo de error comete.

Se medirán dos niveles: el recall de las candidatas, que es el techo que ningún clasificador podrá superar, y las métricas del sistema completo tras la clasificación.

**Separación de los datos.** Para evitar fugas de información:

- Todos los parámetros, umbrales, hiperparámetros y modelos se ajustarán solo con el vídeo de desarrollo.
- Dentro de ese vídeo, la validación cruzada se hará por **bloques espaciales** de la imagen y no por candidatas al azar, porque candidatas vecinas comparten píxeles y sus recortes se solapan.
- La estandarización de descriptores se ajustará solo con los datos de entrenamiento de cada partición.
- El vídeo de evaluación y el de generalización se usarán una única vez, al final, sin reajustar nada.

**Experimentos previstos.**

1. **Fuentes de candidatas:** recall de la segmentación usando solo la correlación frente a la unión de correlación y media.
2. **Comparación de clasificadores:** sin clasificador (todas las candidatas), SVM, Random Forest y CNN, con precisión, recall, F1 y matriz de confusión.
3. **Canales de la CNN:** solo correlación frente a correlación y media.
4. **Importancia de descriptores** según el Random Forest, para ver qué medidas separan mejor las clases.
5. **Umbral de decisión:** curva precisión-recall de cada clasificador para elegir el punto de trabajo.
6. **Generalización:** el sistema completo aplicado al vídeo de otro laboratorio sin reajustar.
7. **Curvas de actividad:** inspección de las curvas ΔF/F de aciertos y falsos positivos, que deberían diferenciarse por la presencia de transitorios de calcio.

## 6. Estado del arte y bibliografía

Los primeros métodos automáticos separaron las señales de las neuronas con PCA e ICA [1]. Después se impuso la factorización de matrices no negativa con restricciones (CNMF), que descompone el vídeo en huellas espaciales y señales temporales y es la base de CaImAn [2, 4]. Suite2p sigue una idea parecida, optimizada para grabaciones con miles de neuronas [3]. En paralelo, las redes convolucionales han mostrado buenos resultados detectando neuronas a partir de imágenes resumen [5] o directamente del vídeo con convoluciones espaciotemporales [6]. Nuestro sistema se sitúa entre ambos enfoques: segmentación clásica sobre imágenes resumen, como fase de propuesta de candidatas, seguida de clasificadores clásicos y una CNN ligera.

1. Mukamel, E. A., Nimmerjahn, A. y Schnitzer, M. J. (2009). Automated analysis of cellular signals from large-scale calcium imaging data. *Neuron*, 63(6), 747–760.
2. Pnevmatikakis, E. A. et al. (2016). Simultaneous denoising, deconvolution, and demixing of calcium imaging data. *Neuron*, 89(2), 285–299.
3. Pachitariu, M. et al. (2017). Suite2p: beyond 10,000 neurons with standard two-photon microscopy. *bioRxiv*, 061507.
4. Giovannucci, A. et al. (2019). CaImAn: an open source tool for scalable calcium imaging data analysis. *eLife*, 8, e38173.
5. Apthorpe, N. et al. (2016). Automatic neuron detection in calcium imaging data using convolutional networks. *Advances in Neural Information Processing Systems 29 (NIPS 2016)*, 3270–3278.
6. Soltanian-Zadeh, S. et al. (2019). Fast and robust active neuron segmentation in two-photon calcium imaging using spatiotemporal deep learning. *PNAS*, 116(17), 8554–8563.

Datos: Neurofinder, CodeNeuro. <https://github.com/codeneuro/neurofinder>

## Pasos del diagrama

1. **Vídeo** — Fotogramas TIFF de dos fotones.
2. **Imágenes resumen** — Media, máximo y correlación local.
3. **Preprocesado** — Gaussiano y top-hat.
4. **Máscara** — Umbral robusto y morfología.
5. **Centros** — LoG en correlación y media.
6. **Watershed** — Una región por neurona.
7. **Descriptores** — Forma e intensidad.
8. **Recortes** — Correlación y media, 2 canales.
9. **Clasificación** — SVM, Random Forest y CNN.
10. **Neuronas** — Regiones aceptadas.
11. **Actividad** — Curvas ΔF/F.
12. **Evaluación** — Precisión, recall y F1.
