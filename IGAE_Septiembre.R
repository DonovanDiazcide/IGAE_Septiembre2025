rm(list = ls()); cat("\014")

# ======================================================
# CARGAR PAQUETES
# ======================================================
library(inegiR)
library(dplyr)
library(lubridate)
library(forecast)   
library(xts)
library(tidyr)
library(zoo)

# Forzar funciones dplyr
select    <- dplyr::select
rename    <- dplyr::rename
mutate    <- dplyr::mutate
filter    <- dplyr::filter
arrange   <- dplyr::arrange
full_join <- dplyr::full_join
bind_rows <- dplyr::bind_rows
drop_na   <- tidyr::drop_na

# ======================================================
# TOKEN INEGI - usa tu token
# ======================================================
token_inegi <- "98c02c3a-8c38-4b22-a4f1-5f5fa56da54e"

# ======================================================
# SERIES: códigos
# ======================================================
series_list <- list(
  IGAE = "737121",
  INDUSTRIAL = "737125",
  FBCF = "741020",
  IMCP = "740933"
)

# Función segura de descarga
descargar_serie_segura <- function(codigo, token, nombre){
  cat("Descargando:", nombre, "...\n")
  s <- tryCatch({
    df <- inegi_series(codigo, token = token)
    if(nrow(df)==0) stop("No hay datos para ", nombre)
    col_fecha <- names(df)[grepl("fecha|date", names(df), ignore.case = TRUE)][1]
    col_valor <- names(df)[sapply(df, is.numeric) & names(df) != col_fecha][1]
    if(is.null(col_valor)) stop("No se encontró columna de valores para ", nombre)
    
    df <- df %>%
      dplyr::select(all_of(col_fecha), all_of(col_valor)) %>%
      dplyr::rename(Date = all_of(col_fecha), 
                    !!nombre := all_of(col_valor)) %>%
      dplyr::mutate(Date = as.Date(Date),
                    !!nombre := as.numeric(!!rlang::sym(nombre)))
    return(df)
  }, error=function(e){
    cat("  ERROR en", nombre, ":", e$message, "\n")
    return(NULL)
  })
  return(s)
}

# Descargar y unir series
lista <- lapply(names(series_list), function(n) {
  descargar_serie_segura(series_list[[n]], token_inegi, n)
})
names(lista) <- names(series_list)
lista <- lista[!sapply(lista,is.null)]
if(length(lista)==0) stop("No se descargó ninguna serie.")
datos_completos <- Reduce(function(x,y) dplyr::full_join(x,y, by="Date"), lista) %>% dplyr::arrange(Date)
cat("\nÚltimas fechas disponibles:", tail(datos_completos$Date,5), "\n")


# ======================================================
# 1. PREPARACIÓN Y FILTRO DE DATOS (Variación Anual)
# ======================================================

# Preparar VA
calcular_va <- function(serie) {
  # Variación Anual: (Actual / Hace 12 meses) - 1 * 100
  va <- ((serie / lag(serie, 12)) - 1) * 100
  return(va)
}

datos_va <- datos_completos %>%
  select(Date, IGAE, INDUSTRIAL, IMCP, FBCF) %>%
  drop_na() %>%
  mutate(
    IGAE_VA = calcular_va(IGAE),
    IND_VA = calcular_va(INDUSTRIAL),
    IMCP_VA = calcular_va(IMCP),
    FBCF_VA = calcular_va(FBCF) 
  ) %>%
  drop_na() %>%
  select(Date, IGAE_VA, IND_VA, IMCP_VA, FBCF_VA)

# Filtro de Régimen: Sólo datos post-2021 (Régimen de Crecimiento)
fecha_inicio_entrenamiento <- as.Date("2021-01-01")
datos_va_filtrado_completo <- datos_va %>%
  filter(Date >= fecha_inicio_entrenamiento)

# Definir la serie IGAE (Y) y las exógenas (X) COMPLETAS
igae_ts_completo <- ts(datos_va_filtrado_completo$IGAE_VA, 
                       frequency = 12, 
                       start = c(year(min(datos_va_filtrado_completo$Date)), 
                                 month(min(datos_va_filtrado_completo$Date))))
xreg_completo <- datos_va_filtrado_completo %>% 
  select(IND_VA, IMCP_VA, FBCF_VA) %>% as.matrix()

cat(sprintf("\n Datos preparados (post-%s).\n", format(min(datos_va_filtrado_completo$Date), "%Y")))


# ======================================================
# 1.1. DIVISIÓN PARA VALIDACIÓN OUT-OF-SAMPLE
# ======================================================
h_validation <- 12 # Meses a reservar para la prueba (Out-of-Sample)

n_total <- length(igae_ts_completo)
cut_index <- n_total - h_validation

if (cut_index <= 12) {
  stop("La serie de tiempo es demasiado corta para una validación out-of-sample con h=", h_validation, ". Muestra de entrenamiento muy pequeña.")
}

# --- 1. Dividir la Variable Dependiente (Y) ---
# Usamos 'val' para distinguirlas de las variables 'completo' usadas para el Goal Seek final.
igae_ts_train_val <- window(igae_ts_completo, end = time(igae_ts_completo)[cut_index])
igae_ts_test_val <- window(igae_ts_completo, start = time(igae_ts_completo)[cut_index + 1])

# --- 2. Dividir las Variables Exógenas (X) ---
xreg_train_val <- xreg_completo[1:cut_index, ]
xreg_test_val <- xreg_completo[(cut_index + 1):n_total, ]

cat("\n--- DETALLES DE LA DIVISIÓN PARA VALIDACIÓN ---\n")
cat("IGAE Train (Validación):", length(igae_ts_train_val), "obs. hasta", paste(end(igae_ts_train_val), collapse = "-"), "\n")
cat("IGAE Test (Validación):", length(igae_ts_test_val), "obs. desde", paste(start(igae_ts_test_val), collapse = "-"), "\n")


# ======================================================
# 2. AJUSTE DEL MODELO ARIMAX (SARIMAX) PARA VALIDACIÓN
# ======================================================

modelo_arimax_val <- auto.arima(
  y = igae_ts_train_val, # Conjunto de entrenamiento
  xreg = xreg_train_val, # Exógenas de entrenamiento
  stepwise = TRUE,
  approximation = FALSE,
  trace = FALSE,
  seasonal = TRUE
)

cat("\n Modelo SARIMAX ajustado con el conjunto de Entrenamiento (Validación).\n")
print(summary(modelo_arimax_val))

# ======================================================
# 2.1. PRONÓSTICO OUT-OF-SAMPLE (OOS)
# ======================================================
pronostico_oos <- forecast(
  object = modelo_arimax_val,
  xreg = xreg_test_val, # <-- Usamos los valores REALES de las exógenas OOS
  h = h_validation
)

# ======================================================
# 2.2. EVALUACIÓN DE LA VALIDACIÓN OUT-OF-SAMPLE
# ======================================================
precision_oos <- accuracy(pronostico_oos, igae_ts_test_val)

cat("\n--- MÉTRICAS DE VALIDACIÓN OUT-OF-SAMPLE (OOS) ---\n")
print(precision_oos)
cat("\nLa fila 'Test set' muestra el rendimiento del modelo en los últimos 12 meses reservados.\n")

# ======================================================
# 2.3. PLOT DE LA VALIDACIÓN OOS
# ======================================================
plot(pronostico_oos,
     main = "Validación Out-of-Sample: IGAE Variación Anual (SARIMAX)",
     xlab = "Fecha",
     ylab = "Variación Anual (%)")
# Añadir la serie de prueba (valores reales) para comparación
lines(igae_ts_test_val, col = "red", lwd = 2)
legend("topleft", legend = c("Pronóstico OOS", "Valores Reales (Test)"), col = c("blue", "red"), lwd = 2, cex = 0.8)


# ======================================================
# 3. AJUSTE FINAL DEL MODELO COMPLETO Y GOAL SEEK
# ======================================================

# Reajustar el modelo con TODA la data disponible (igae_ts_completo y xreg_completo)
# para maximizar la precisión del pronóstico para el Goal Seek.
modelo_arimax_final <- auto.arima(
  y = igae_ts_completo,
  xreg = xreg_completo,
  stepwise = TRUE,
  approximation = FALSE,
  trace = FALSE,
  seasonal = TRUE 
)

cat("\n--- MODELO FINAL (COMPLETO) PARA PRONÓSTICO ---\n")
print(summary(modelo_arimax_final))

# ======================================================
# 4. IMPLEMENTACIÓN DEL GOAL SEEK (Búsqueda Iterativa)
# ======================================================

consenso <- 1.0 # Objetivo
h <- 1 # Pronóstico a 1 paso (Septiembre 2025)
tolerancia <- 0.01 

# PARÁMETROS FIJOS: Usamos el último dato de las variables
industria_fija_sep_2025 <- tail(datos_va_filtrado_completo$IND_VA, 1)
fbcf_fija_sep_2025 <- tail(datos_va_filtrado_completo$FBCF_VA, 1) 

# Parámetros a Buscar (IMCP)
consumo_inicio <- 0.5 # Punto de inicio para la búsqueda
consumo_paso <- 0.1 
max_iteraciones <- 50
pronostico_actual <- 0
iter <- 0
consumo_encontrado <- NA

cat("\n--- Ejecutando Búsqueda de Escenario (Goal Seek) ---\n")
cat(sprintf("Objetivo IGAE: %.1f%% (Datos Fijos: Industrial=%.2f%%, FBCF=%.2f%%)\n", 
            consenso, industria_fija_sep_2025, fbcf_fija_sep_2025))

while (abs(pronostico_actual - consenso) > tolerancia && iter < max_iteraciones) {
  # 1. Definir el escenario (3 variables exógenas)
  escenario_fuerza <- data.frame(
    IND_VA = rep(industria_fija_sep_2025, h), 
    IMCP_VA = rep(consumo_inicio, h),         # Consumo VARIABLE (Buscado)
    FBCF_VA = rep(fbcf_fija_sep_2025, h)      
  )
  xreg_forecast <- as.matrix(escenario_fuerza)
  
  # 2. Generar el pronóstico
  pronostico <- forecast(
    object = modelo_arimax_final,  # <--- Usamos el modelo FINAL ajustado con todos los datos
    xreg = xreg_forecast, 
    h = h 
  )
  pronostico_actual <- pronostico$mean[h]
  
  # 3. Ajustar la variable de búsqueda (Consumo)
  diferencia <- consenso - pronostico_actual
  
  if (diferencia > 0) {
    # El pronóstico es bajo, necesitamos MÁS crecimiento de Consumo
    consumo_inicio <- consumo_inicio + consumo_paso
  } else {
    # El pronóstico es alto, necesitamos MENOS crecimiento de Consumo
    consumo_inicio <- consumo_inicio - consumo_paso
  }
  
  iter <- iter + 1
}

# Finalizar la búsqueda
if (abs(pronostico_actual - consenso) <= tolerancia) {
  consumo_encontrado <- consumo_inicio
}


# --- 5. RESULTADO Y CONCLUSIÓN DEL ESCENARIO ---

cat("\n--- RESULTADO DEL ANÁLISIS DE ESCENARIO CONDICIONAL (Sep 2025) ---\n")

if (!is.na(consumo_encontrado)) {
  cat(sprintf("     -> Pronóstico IGAE (Resultado Final): **%.2f%%**\n", pronostico_actual))
  cat(sprintf("     **JUSTIFICACIÓN MACROECONÓMICA:**\n"))
  cat(sprintf("     Para que el IGAE alcance el %.1f%%, el **Indicador Mensual del Consumo Privado (IMCP)** debe crecer a la siguiente tasa:\n", consenso))
  cat(sprintf("     - **Consumo Privado (IMCP):** **%.2f%%** (Variación Anual requerida)\n", consumo_encontrado))
  cat(sprintf("     - **Actividad Industrial:** **%.2f%%** (VA) [Dato Fijo]\n", industria_fija_sep_2025))
  cat(sprintf("     - **FBCF (Inversión):** **%.2f%%** (VA) [Dato Fijo]\n", fbcf_fija_sep_2025))
} else {
  cat("La búsqueda no convergió al 1.0%% dentro de los límites y las iteraciones.\n")
}

cat("\n--- Proyecciones de Sep 2025 para Justificación ---\n")
proyecciones_sep_2025 <- data.frame(
  IGAE = pronostico_actual,
  Industrial = industria_fija_sep_2025,
  Consumo = ifelse(is.na(consumo_encontrado), consumo_inicio, consumo_encontrado),
  FBCF = fbcf_fija_sep_2025
)
print(round(proyecciones_sep_2025, 2))
