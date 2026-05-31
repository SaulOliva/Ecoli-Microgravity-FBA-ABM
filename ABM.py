import pygame
import numpy as np
import random
import matplotlib.pyplot as plt

# --- DATOS DEL FBA (iML1515 - Microgravedad) ---
DATOS_FBA = {
    "mu": 0.2752,        # tasa máxima de crecimiento (h⁻¹)
    "q_gluc": 10.0,      # consumo máximo de glucosa (mmol/gDW·h)
    "q_ac": 10.9578,     # producción acetato
    "q_form": 16.9963,   # producción formiato
    "q_etoh": 4.9011,    # producción etanol
    "q_o2": 3.0          # consumo máximo de oxígeno (mmol/gDW·h)
}

# --- PARÁMETROS BIOLÓGICOS ---
KS_GLUCOSA = 1.0           # Constante Monod glucosa (mM)
KS_O2 = 0.01               # Constante Monod oxígeno (mM)

# Rendimiento biomasa/sustrato (gDW producida por mmol de glucosa)
Y_XS = 0.3                

# Umbrales
ACTIVIDAD_GLUC = 0.05      
ACTIVIDAD_O2 = 0.002       
DIVISION_GLUC = 0.1        
DIVISION_O2 = 0.002        
BIOMASA_DIVISION = 2.0     # dividir cuando biomasa ≥ 2.0 (antes 1.0)

# Muerte
DECAY = 0.005              

# EPS y difusión
PROD_EPS = 0.03            
DIFUSION_EPS = 0.02        
SENSIBILIDAD_EPS = 3.0     
FACTOR_OBSTRUCCION = 0.15  

# Movimiento
MOVILIDAD_BASE = 1.5       

# Degradación de ácidos
DEGRADACION_ACIDO = 0.001  # 0.1% por paso

# Tiempo y visualización
ANCHO, ALTO = 800, 600
TAM_CELDA = 5
FPS = 30
DT_BASE = 0.02             # 1.2 min/step

class Bacteria:
    def __init__(self, x, y):
        self.pos = np.array([float(x), float(y)])
        self.biomasa = 0.5

    def actualizar(self, dt, mundo):
        ix = int(np.clip(self.pos[0] // TAM_CELDA, 0, mundo.cols - 1))
        iy = int(np.clip(self.pos[1] // TAM_CELDA, 0, mundo.filas - 1))

        glucosa = max(0, mundo.grid_glucosa[ix, iy])
        o2 = max(0, mundo.grid_o2[ix, iy])
        
        # Factores de disponibilidad (Monod)
        factor_g = glucosa / (KS_GLUCOSA + glucosa) if glucosa > 0 else 0
        factor_o = o2 / (KS_O2 + o2) if o2 > 0 else 0
        
        if glucosa > ACTIVIDAD_GLUC and o2 > ACTIVIDAD_O2:
            # Consumo de glucosa (depende de disponibilidad)
            q_gluc_real = DATOS_FBA["q_gluc"] * factor_g
            consumo_gluc = min(glucosa, q_gluc_real * dt * self.biomasa)
            mundo.grid_glucosa[ix, iy] -= consumo_gluc
            
            # Consumo de oxígeno (depende de disponibilidad)
            q_o2_real = DATOS_FBA["q_o2"] * factor_o
            consumo_o2 = min(o2, q_o2_real * dt * self.biomasa)
            mundo.grid_o2[ix, iy] -= consumo_o2
            
          # CRECIMIENTO LIMITADO POR:
            # 1) tasa metabólica máxima (mu)
            # 2) disponibilidad real de sustrato

            mu_real = DATOS_FBA["mu"] * factor_g * factor_o

            # crecimiento máximo permitido por FBA
            crecimiento_por_mu = mu_real * self.biomasa * dt

            # crecimiento permitido por glucosa consumida
            crecimiento_por_sustrato = consumo_gluc * Y_XS

            # usar el límite más restrictivo
            delta_biomasa = min(crecimiento_por_mu, crecimiento_por_sustrato)

            self.biomasa += delta_biomasa
            
            # Secreción de ácidos (proporcional al consumo de glucosa)
            # La fermentación ocurre cuando hay poco O₂
            proporcion_fermentacion = 1.0 - factor_o
            # Calcular flujos reales basados en el consumo de glucosa
            factor_ac = DATOS_FBA["q_ac"] / DATOS_FBA["q_gluc"]
            factor_form = DATOS_FBA["q_form"] / DATOS_FBA["q_gluc"]
            factor_etoh = DATOS_FBA["q_etoh"] / DATOS_FBA["q_gluc"]
            
            mundo.grid_ac[ix, iy] += consumo_gluc * factor_ac * proporcion_fermentacion
            mundo.grid_form[ix, iy] += consumo_gluc * factor_form * proporcion_fermentacion
            mundo.grid_etoh[ix, iy] += consumo_gluc * factor_etoh * proporcion_fermentacion
            
            # EPS proporcional al metabolismo fermentativo
            eps_prod = min(
                0.02,
                PROD_EPS * consumo_gluc * proporcion_fermentacion
            )

            mundo.grid_eps[ix, iy] += eps_prod
                        
            # Muerte por inanición
            if glucosa < 0.1 and o2 < 0.001:
                self.biomasa -= DECAY * dt
            
            if self.biomasa <= 0.1:
                return False
            
            # Movimiento dependiente de EPS
            eps_local = mundo.grid_eps[ix, iy]
            movilidad = 1.0 / (1 + eps_local * SENSIBILIDAD_EPS)
            self.pos += np.random.uniform(-MOVILIDAD_BASE, MOVILIDAD_BASE, 2) * movilidad * dt
            self.pos = np.clip(self.pos, [0, 0], [mundo.ancho, mundo.alto])
            
            return True
        return False

    def dividir(self, glucosa, o2):
        # División cuando biomasa ≥ BIOMASA_DIVISION (2.0)
        if self.biomasa >= BIOMASA_DIVISION and glucosa > DIVISION_GLUC and o2 > DIVISION_O2:
            self.biomasa = BIOMASA_DIVISION / 2  # 1.0
            angulo = random.uniform(0, 2*np.pi)
            dx = np.cos(angulo) * 5
            dy = np.sin(angulo) * 5
            return Bacteria(self.pos[0] + dx, self.pos[1] + dy)
        return None

def difusion_con_eps(grid, eps_grid, D_base=0.15, factor_obstruccion=0.15):
    nueva = grid.copy()
    h, w = grid.shape
    for i in range(1, h-1):
        for j in range(1, w-1):
            D = D_base / (1 + eps_grid[i, j] * factor_obstruccion)
            D = min(D, 0.25)
            nueva[i, j] = grid[i, j] * (1 - 4*D) + D * (
                grid[i+1, j] + grid[i-1, j] + grid[i, j+1] + grid[i, j-1])
    return np.maximum(nueva, 0)

def difusion_casera(grid, D=0.1):
    nueva = grid.copy()
    h, w = grid.shape
    for i in range(1, h-1):
        for j in range(1, w-1):
            nueva[i, j] = grid[i, j] * (1 - 4*D) + D * (
                grid[i+1, j] + grid[i-1, j] + grid[i, j+1] + grid[i, j-1])
    return np.maximum(nueva, 0)

class Mundo:
    def __init__(self):
        self.ancho = ANCHO
        self.alto = ALTO
        self.cols = ANCHO // TAM_CELDA
        self.filas = ALTO // TAM_CELDA
        self.grid_glucosa = np.full((self.cols, self.filas), 30.0)  # Reducido a 30 mM
        self.grid_o2 = np.full((self.cols, self.filas), 0.02)
        self.grid_ac = np.zeros((self.cols, self.filas))
        self.grid_form = np.zeros((self.cols, self.filas))
        self.grid_etoh = np.zeros((self.cols, self.filas))
        self.grid_eps = np.zeros((self.cols, self.filas))
        
        # Empezar con más bacterias (50) 
        self.bacterias = []
        for _ in range(50):
            x = ANCHO//2 + random.randint(-50, 50)
            y = ALTO//2 + random.randint(-50, 50)
            self.bacterias.append(Bacteria(x, y))
    
    def update(self, dt):
        nuevas = []
        for b in self.bacterias:
            ix = int(b.pos[0] // TAM_CELDA)
            iy = int(b.pos[1] // TAM_CELDA)
            if 0 <= ix < self.cols and 0 <= iy < self.filas:
                g = self.grid_glucosa[ix, iy]
                o = self.grid_o2[ix, iy]
                if b.actualizar(dt, self):
                    hija = b.dividir(g, o)
                    if hija:
                        nuevas.append(hija)
        self.bacterias.extend(nuevas)
        
        # Difusión de metabolitos
        self.grid_ac = difusion_casera(self.grid_ac, D=0.03)
        self.grid_form = difusion_casera(self.grid_form, D=0.03)
        self.grid_etoh = difusion_casera(self.grid_etoh, D=0.05)
        self.grid_eps = difusion_casera(self.grid_eps, D=DIFUSION_EPS)
        
        # Degradación de ácidos
        self.grid_ac *= (1 - DEGRADACION_ACIDO)
        self.grid_form *= (1 - DEGRADACION_ACIDO)
        self.grid_etoh *= (1 - DEGRADACION_ACIDO * 2)  # El etanol se degrada más rápido
        
        # O₂ y glucosa: difusión afectada por EPS
        self.grid_o2 = difusion_con_eps(self.grid_o2, self.grid_eps, D_base=0.22, factor_obstruccion=FACTOR_OBSTRUCCION)
        self.grid_glucosa = difusion_con_eps(self.grid_glucosa, self.grid_eps, D_base=0.15, factor_obstruccion=FACTOR_OBSTRUCCION)
        
        # Renovación de oxígeno desde los bordes
        self.grid_o2[0:10, :] = 0.276
        self.grid_o2[-10:, :] = 0.276
        self.grid_o2[:, 0:10] = 0.276
        self.grid_o2[:, -10:] = 0.276
# --- INICIALIZACIÓN ---
pygame.init()
ventana = pygame.display.set_mode((ANCHO, ALTO))
pygame.display.set_caption("Biofilm Microgravedad")
reloj = pygame.time.Clock()
mundo = Mundo()
font = pygame.font.Font(None, 24)

# Historiales
historico_tiempo = []
historico_bacterias = []
historico_glucosa = []
historico_acido = []
historico_o2 = []
tiempo = 0.0
paso = 0
velocidad = 1.0

# --- BUCLE PRINCIPAL ---
while True:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            # Mostrar gráficas
            plt.figure(figsize=(15, 4))
            
            plt.subplot(1, 4, 1)
            plt.plot(historico_tiempo, historico_bacterias)
            plt.xlabel('Tiempo (horas)')
            plt.ylabel('Número de bacterias')
            plt.title('Crecimiento poblacional')
            plt.grid(True, alpha=0.3)
            
            plt.subplot(1, 4, 2)
            plt.plot(historico_tiempo, historico_glucosa, label='Glucosa', color='blue')
            plt.plot(historico_tiempo, historico_acido, label='Ácido', color='red')
            plt.xlabel('Tiempo (horas)')
            plt.ylabel('Concentración (mM)')
            plt.title('Nutrientes y desechos')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            plt.subplot(1, 4, 3)
            plt.plot(historico_tiempo, historico_o2, label='Oxígeno', color='cyan')
            plt.xlabel('Tiempo (horas)')
            plt.ylabel('O₂ (mM)')
            plt.title('Oxígeno en el centro')
            plt.grid(True, alpha=0.3)
            
            plt.subplot(1, 4, 4)
            if len(historico_bacterias) > 1:
                crecimiento = np.diff(historico_bacterias) / np.diff(historico_tiempo)
                plt.plot(historico_tiempo[1:], crecimiento)
                plt.xlabel('Tiempo (horas)')
                plt.ylabel('Tasa de crecimiento (bacterias/h)')
                plt.title('Tasa de crecimiento')
            plt.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
            pygame.quit()
            exit()
        
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_UP:
                velocidad = min(velocidad + 0.2, 10.0)
                print(f"Velocidad: {velocidad:.1f}x")
            elif event.key == pygame.K_DOWN:
                velocidad = max(velocidad - 0.2, 0.2)
                print(f"Velocidad: {velocidad:.1f}x")
            elif event.key == pygame.K_SPACE:
                velocidad = 1.0
                print("Velocidad: 1.0x (normal)")
            elif event.key == pygame.K_r:
                mundo = Mundo()
                tiempo = 0.0
                historico_tiempo = []
                historico_bacterias = []
                historico_glucosa = []
                historico_acido = []
                historico_o2 = []
                paso = 0
                print("Simulación reiniciada")

    dt = DT_BASE * velocidad
    tiempo += dt
    mundo.update(dt)
    
    # Guardar datos cada 20 pasos
    if paso % 20 == 0:
        historico_tiempo.append(tiempo)
        historico_bacterias.append(len(mundo.bacterias))
        # Medir O₂ SOLO en el centro (pequeña región) 
        centro_x = slice(mundo.cols//2 - 10, mundo.cols//2 + 10)
        centro_y = slice(mundo.filas//2 - 10, mundo.filas//2 + 10)
        if centro_x.start >= 0 and centro_x.stop <= mundo.cols and centro_y.start >= 0 and centro_y.stop <= mundo.filas:
            historico_glucosa.append(np.mean(mundo.grid_glucosa[centro_x, centro_y]))
            historico_o2.append(np.mean(mundo.grid_o2[centro_x, centro_y]))
        else:
            historico_glucosa.append(np.mean(mundo.grid_glucosa))
            historico_o2.append(np.mean(mundo.grid_o2))
        historico_acido.append(np.max(mundo.grid_ac + mundo.grid_form))
    
    # --- DIBUJO ---
    ventana.fill((0, 0, 0))
    
    # Metabolitos
    for i in range(mundo.cols):
        for j in range(mundo.filas):
            acidos = mundo.grid_ac[i, j] + mundo.grid_form[i, j]
            eps = mundo.grid_eps[i, j]
            o2 = mundo.grid_o2[i, j]
            
            if acidos > 0.1:
                # ROJO: ácido
                r = min(255, int(acidos * 15))
                pygame.draw.rect(ventana, (r, 0, 0), 
                               (i*TAM_CELDA, j*TAM_CELDA, TAM_CELDA, TAM_CELDA))
            elif o2 < 0.05:
                # PÚRPURA: hipoxia
                intensidad = int(255 * (1 - o2/0.05))
                pygame.draw.rect(ventana, (intensidad, 0, intensidad), 
                               (i*TAM_CELDA, j*TAM_CELDA, TAM_CELDA, TAM_CELDA))
            elif eps > 0.1:
                # VERDE: EPS
                g = min(180, int(eps * 40))
                pygame.draw.rect(ventana, (0, g, 0), 
                               (i*TAM_CELDA, j*TAM_CELDA, TAM_CELDA, TAM_CELDA))
    
    # Bacterias
    for b in mundo.bacterias:
        if b.biomasa > 1.5:
            color = (255, 255, 100)  # Amarillo neón (cerca de división)
        else:
            color = (0, 255, 0)       # Verde brillante
        pygame.draw.circle(ventana, color, (int(b.pos[0]), int(b.pos[1])), 3)
    
    # Textos en pantalla
    textos = [
        f"Bacterias: {len(mundo.bacterias)}",
        f"Tiempo: {tiempo:.1f} h",
        f"Velocidad: {velocidad:.1f}x",
        f"Glucosa centro: {historico_glucosa[-1] if historico_glucosa else 30:.1f} mM",
        f"Ácido max: {historico_acido[-1] if historico_acido else 0:.1f} mM",
        f"O₂ centro: {historico_o2[-1] if historico_o2 else 0.276:.3f} mM"
    ]
    for i, txt in enumerate(textos):
        ventana.blit(font.render(txt, True, (255, 255, 255)), (10, 10 + i*25))
    
    pygame.display.flip()
    reloj.tick(FPS)
    paso += 1