import numpy as np
import matplotlib.pyplot as plt
import math

class GliderDesign:
    """
    Класс для расчета параметров планера на основе книги 'The Glider' (Stelio Frati, 1946).
    """

    def __init__(self, name, span_b, total_weight_W, area_S, 
                 chord_root, chord_tip, 
                 fuselage_drag_coeff_Cdf, fuselage_area_Sf,
                 tail_drag_coeff_Cdt, tail_area_St_geo,
                 wheel_drag_coeff_Cdw, wheel_area_Sw):
        """
        Инициализация основных параметров (Глава 7).
        """
        self.name = name
        self.b = span_b                # Размах крыла (м) 
        self.W = total_weight_W        # Общий вес (кг) 
        self.S = area_S                # Площадь крыла (м2) 
        
        # Геометрические параметры
        self.AR = (self.b ** 2) / self.S  # Удлинение крыла 
        self.wing_loading = self.W / self.S  # Нагрузка на крыло (кг/м2) 
        self.MAC = self.S / self.b     # Средняя аэродинамическая хорда (приближенно) 
        
        # Хорды (для расчета распределения) 
        self.chord_root = chord_root
        self.chord_tip = chord_tip
        
        # Параметры вредного сопротивления (Глава 6)
        # Cd_total = Cd_wing + Cd_fuselage + Cd_tail + Cd_gear
        self.Cdf_ref = fuselage_drag_coeff_Cdf
        self.Sf = fuselage_area_Sf
        self.Cdt_ref = tail_drag_coeff_Cdt
        self.St_geo = tail_area_St_geo
        self.Cdw_ref = wheel_drag_coeff_Cdw
        self.Sw_geo = wheel_area_Sw
        
        # Плотность воздуха (стандартная атмосфера, но Фрати использует тех. единицу 0.125 kg*s^2/m^4)
        # В СИ (кг/м^3) rho = 1.225. Фрати в примере использует 0.125.
        # Чтобы формулы работали корректно в СИ, будем использовать 1.225, 
        # но учитывать коэффициенты из книги.
        self.rho = 1.225 

        # Результаты расчетов
        self.polar_data = [] # Список словарей с данными поляры

    def calc_geometry_reduction(self):
        """
        Расчет коэффициентов редукции для крыла с переменным профилем (Глава 3, §17).
        Используется для интерполяции характеристик между корневым и концевым профилем.
        
        """
        # Площадь полукрыла
        semi_span = self.b / 2
        S_root_influence = (self.chord_root + self.MAC) / 2 * (semi_span / 2) * 2 # Упрощенно по Фрати
        S_tip_influence = (self.MAC + self.chord_tip) / 2 * (semi_span / 2) * 2
        
        # Коэффициенты редукции X1 и X2
        self.X1 = S_root_influence / self.S
        self.X2 = S_tip_influence / self.S
        
        print(f"--- Геометрические параметры [{self.name}] ---")
        print(f"Размах: {self.b} м, Площадь: {self.S} м2")
        print(f"Удлинение (AR): {self.AR:.2f}")
        print(f"Нагрузка на крыло: {self.wing_loading:.2f} кг/м2")
        print(f"Коэффициенты редукции профилей: X1={self.X1:.2f}, X2={self.X2:.2f}\n")

    def calc_parasite_drag(self):
        """
        Расчет коэффициентов вредного сопротивления (Глава 3, §18; Глава 6, §31).
        Добавляются к сопротивлению крыла.
        
        """
        # Cd приведенный к площади крыла
        self.Cd_fuselage_reduced = self.Cdf_ref * (self.Sf / self.S)
        self.Cd_tail_reduced = self.Cdt_ref * (self.St_geo / self.S)
        self.Cd_gear_reduced = self.Cdw_ref * (self.Sw_geo / self.S)
        
        self.Cd_parasite_total = (self.Cd_fuselage_reduced + 
                                  self.Cd_tail_reduced + 
                                  self.Cd_gear_reduced)
        
        # Добавляем небольшой запас на интерференцию (как в примере Фрати) 
        self.Cd_parasite_total_adjusted = round(self.Cd_parasite_total + 0.0003, 4)
        
        print(f"--- Вредное сопротивление ---")
        print(f"Cd фюзеляжа (прив.): {self.Cd_fuselage_reduced:.5f}")
        print(f"Cd оперения (прив.): {self.Cd_tail_reduced:.5f}")
        print(f"Cd шасси (прив.): {self.Cd_gear_reduced:.5f}")
        print(f"Cd вредное итоговое (с учетом интерференции): {self.Cd_parasite_total_adjusted:.5f}\n")

    def calc_aerodynamics(self, root_polar, tip_polar, twist_deg=-3):
        """
        Расчет аэродинамических характеристик крыла и планера в целом.
        (Глава 3 и Глава 6, Пример расчета).
        
        root_polar: список кортежей (alpha, Cl, Cd) для корневого профиля (AR=5)
        tip_polar: список кортежей (alpha, Cl, Cd) для концевого профиля (AR=5)
        twist_deg: геометрическая крутка крыла 
        """
        
        print(f"--- Аэродинамический расчет (Поляра) ---")
        print(f"{'Alpha':>6} | {'CL_wing':>7} | {'Cd_wing':>7} | {'Cd_tot':>7} | {'E (L/D)':>7} | {'Vx (km/h)':>9} | {'Vy (m/s)':>8}")

        # Предполагаем, что root_polar является ведущим списком углов атаки
        for r_alpha, r_cl, r_cd in root_polar:
            
            # 1. Интерполяция профилей с учетом крутки
            # Для концевого профиля берем угол alpha + twist 
            # (Упрощенно берем ближайшее значение или интерполируем вручную, здесь для примера линейный поиск)
            
            t_alpha_eff = r_alpha + twist_deg
            # Простейшая линейная интерполяция для tip_polar
            t_cl, t_cd = self._interpolate_polar(tip_polar, t_alpha_eff)
            
            # 2. Расчет коэффициентов крыла (AR=5) с учетом редукции 
            # CL = CL_root * X1 + CL_tip * X2
            CL_wing_ar5 = (r_cl * self.X1) + (t_cl * self.X2)
            Cd_wing_ar5 = (r_cd * self.X1) + (t_cd * self.X2)
            
            # 3. Коррекция на удлинение (Aspect Ratio)
            # Пересчет с лабораторного AR=5 на реальный AR планера.
            # Формула Фрати: Delta_Cd = (2 * CL^2 / pi) * (1/AR1 - 1/AR2) 
            # Примечание: Фрати использует коэффициент 2 перед CL^2, что отличается от современной теории (1/pi*e*AR),
            # но мы следуем книге.
            
            AR1 = 5.0
            AR2 = self.AR
            delta_Cd_induced = (2 * (CL_wing_ar5**2) / np.pi) * (1/AR1 - 1/AR2)
            
            Cd_wing_real = Cd_wing_ar5 - delta_Cd_induced # Вычитаем, так как AR увеличивается 
            # В примере книги знак может меняться в зависимости от того, как записана формула,
            # но физически увеличение удлинения уменьшает индуктивное сопротивление.
            # Если формула (1/AR1 - 1/AR2) > 0 (так как 1/5 > 1/15), то Delta положительная.
            # Фрати в примере [637] вычитает Delta из Cd (Cd' = Cd - DeltaCd).
            
            # 4. Полное сопротивление планера 
            Cd_total = Cd_wing_real + self.Cd_parasite_total_adjusted
            
            # 5. Аэродинамическое качество E 
            E = CL_wing_ar5 / Cd_total if Cd_total > 0 else 0
            
            # 6. Скорости полета (Глава 5)
            # Горизонтальная скорость Vx 
            # Vx = 41.4 * sqrt(1/CL) (для конкретного примера)
            # Общая формула: Vx = sqrt( (2 * W/S) / (rho * CL) )
            if CL_wing_ar5 > 0:
                Vx_ms = math.sqrt((2 * self.wing_loading) / (self.rho * CL_wing_ar5))
                Vx_kmh = Vx_ms * 3.6
                
                # Вертикальная скорость (снижение) Vy 
                # Vy = Vx / E
                Vy_ms = Vx_ms / E
            else:
                Vx_kmh = 0
                Vy_ms = 0

            # Сохраняем данные
            data_point = {
                'alpha': r_alpha,
                'CL': CL_wing_ar5,
                'Cd_wing': Cd_wing_real,
                'Cd_total': Cd_total,
                'E': E,
                'Vx': Vx_kmh,
                'Vy': Vy_ms
            }
            self.polar_data.append(data_point)
            
            print(f"{r_alpha:6.1f} | {CL_wing_ar5:7.3f} | {Cd_wing_real:7.4f} | {Cd_total:7.4f} | {E:7.1f} | {Vx_kmh:9.1f} | {Vy_ms:8.2f}")

    def _interpolate_polar(self, polar_list, target_alpha):
        """Вспомогательная функция интерполяции данных поляры"""
        # Сортируем по углу атаки
        sorted_polar = sorted(polar_list, key=lambda x: x[0])
        
        # Экстраполяция (простая, края)
        if target_alpha <= sorted_polar[0][0]:
            return sorted_polar[0][1], sorted_polar[0][2]
        if target_alpha >= sorted_polar[-1][0]:
            return sorted_polar[-1][1], sorted_polar[-1][2]
            
        # Линейная интерполяция
        for i in range(len(sorted_polar) - 1):
            a1, cl1, cd1 = sorted_polar[i]
            a2, cl2, cd2 = sorted_polar[i+1]
            if a1 <= target_alpha <= a2:
                fraction = (target_alpha - a1) / (a2 - a1)
                cl = cl1 + (cl2 - cl1) * fraction
                cd = cd1 + (cd2 - cd1) * fraction
                return cl, cd
        return 0, 0

    def calc_stability_tails(self, Dh_horiz, Dh_vert):
        """
        Расчет площадей оперения на основе коэффициентов устойчивости (Глава 4).
        Dh_horiz: плечо ГО (расстояние от ЦТ до ЦД оперения)
        Dh_vert: плечо ВО
        """
        print(f"\n--- Расчет устойчивости и оперения (Глава 4) ---")
        
        # Горизонтальное оперение 
        # K (tail volume ratio) = (Sw * MAC) / (St * Dh)
        # Фрати рекомендует K = 2.0 (среднее между 1.8 и 2.2) 
        K_horiz = 2.0
        St_required = (self.S * self.MAC) / (K_horiz * Dh_horiz) # 
        
        print(f"Требуемая площадь ГО (при K={K_horiz}, плечо={Dh_horiz}м): {St_required:.2f} м2")
        
        # Вертикальное оперение 
        # Svt = K * (W * b) / Dh^2
        # Фрати рекомендует K = 0.004 для средних планеров 
        K_vert = 0.004
        Svt_required = K_vert * (self.W * self.b) / (Dh_vert ** 2)
        
        print(f"Требуемая площадь ВО (при K={K_vert}, плечо={Dh_vert}м): {Svt_required:.2f} м2")

    def calc_structural_loads(self, load_factor_n=3.5, safety_factor=2.0):
        """
        Расчет полетных нагрузок на крыло (Глава 9).
        
        """
        print(f"\n--- Расчет нагрузок (Глава 9) ---")
        
        # Расчетная нагрузка на крыло (при макс. подъемной силе) 
        # L = 2 * n * (W_total - W_wing)
        # Оценим вес крыла как примерный процент от общего (например 40% для деревянного планера тех лет)
        # или воспользуемся данными из примера Гл. 9 (W=300, Wwing=100)
        W_wing_est = self.W * 0.35 # Приблизительная оценка
        
        Design_Load = safety_factor * load_factor_n * (self.W - W_wing_est)
        
        print(f"Эксплуатационная перегрузка n: {load_factor_n}")
        print(f"Коэффициент безопасности: {safety_factor}")
        print(f"Расчетная нагрузка на крыло (Total Design Load): {Design_Load:.1f} кг")
        
        # Расчет на срез и изгиб в корне крыла (консоль)
        # Полукрыло
        P_half = Design_Load / 2
        print(f"Нагрузка на полукрыло: {P_half:.1f} кг")
        
        # Максимальный изгибающий момент в корне (приближенно как балка с распред. нагрузкой)
        # Центр давления ~ 42-45% полуразмаха для трапециевидного крыла
        # Для простоты берем 0.45 * (b/2)
        arm = 0.45 * (self.b / 2)
        Bending_Moment_Root = P_half * arm
        
        print(f"Изгибающий момент в корне (приближенно): {Bending_Moment_Root:.1f} кг*м")
        
        return Bending_Moment_Root

    def calc_spar_sizing(self, bending_moment_kgm, spar_height_cm, sigma_comp_kg_cm2=380):
        """
        Расчет сечения лонжерона (Глава 9, §57).
        Используется коробчатый лонжерон.
        bending_moment: кг*м
        spar_height: см (H)
        sigma_comp: допустимое напряжение сжатия (для ели ~380 кг/см2 )
        """
        print(f"\n--- Расчет лонжерона (Глава 9, §57) ---")
        
        Mf_kgcm = bending_moment_kgm * 100 # перевод в кг*см
        
        # Примем ширину полки лонжерона B = H / 2 (рекомендация Фрати )
        B = spar_height_cm / 2
        H = spar_height_cm
        
        # Формула для внутренней высоты V (пустоты) симметричного коробчатого лонжерона
        # V^3 = H^3 - (6 * Mf * H) / (sigma * B) 
        
        term = (6 * Mf_kgcm * H) / (sigma_comp_kg_cm2 * B)
        V3 = H**3 - term
        
        if V3 < 0:
            print("ОШИБКА: Заданная высота лонжерона недостаточна для нагрузки!")
            return
            
        V = V3 ** (1/3)
        
        # Толщина полки S = (H - V) / 2 
        S = (H - V) / 2
        
        print(f"Высота лонжерона H: {H} см")
        print(f"Ширина лонжерона B: {B} см")
        print(f"Расчетная толщина полки S: {S:.2f} см")
        print(f"Площадь сечения полок: {2*S*B:.2f} см2")

    def plot_polar(self):
        """Построение графика поляры (как на рис 3-10 и 6-6)"""
        if not self.polar_data:
            print("Нет данных для построения.")
            return

        CLs = [d['CL'] for d in self.polar_data]
        Cds = [d['Cd_total'] for d in self.polar_data]
        Es = [d['E'] for d in self.polar_data]
        Vys = [d['Vy'] for d in self.polar_data]
        Vxs = [d['Vx'] for d in self.polar_data]

        plt.figure(figsize=(10, 6))
        
        # Поляра Лилиенталя
        plt.subplot(1, 2, 1)
        plt.plot(Cds, CLs, 'b-', label='Поляра планера')
        plt.title('Поляра (CL vs Cd)')
        plt.xlabel('Cd')
        plt.ylabel('CL')
        plt.grid(True)
        plt.legend()
        plt.gca().invert_yaxis() # Часто рисуют инвертировано, но Фрати рис 3-10 CL вверх. Оставим классику.
        plt.gca().invert_yaxis() # Отмена инверсии, CL вверх растет

        # Скоростная поляра (Годограф скоростей)
        plt.subplot(1, 2, 2)
        plt.plot(Vxs, Vys, 'r-', label='Скорость снижения')
        plt.title('Скоростная поляра (Vy vs Vx)')
        plt.xlabel('Vx (км/ч)')
        plt.ylabel('Vy (м/с)')
        plt.gca().invert_yaxis() # Vy вниз - снижение
        plt.grid(True)
        
        plt.tight_layout()
        plt.show()

# --- ЗАПУСК РАСЧЕТА НА ОСНОВЕ ПРИМЕРА ИЗ ГЛАВЫ 6 ---

if __name__ == "__main__":
    # Данные из Примера "Sample of an Aerodynamic Calculation for a glider" 
    # Планер 15 метров
    
    glider = GliderDesign(
        name="Frati Example Glider 15m",
        span_b=15.0,
        total_weight_W=250.0,
        area_S=15.0,
        chord_root=1.4,
        chord_tip=0.6,
        # Вредное сопротивление
        fuselage_drag_coeff_Cdf=0.05,  # Cd 
        fuselage_area_Sf=0.48,         # Мидель фюзеляжа
        tail_drag_coeff_Cdt=0.004,     # Cd профиля оперения
        tail_area_St_geo=3.0,          # Площадь ГО + ВО (2.1 + 0.9) 
        wheel_drag_coeff_Cdw=0.15,
        wheel_area_Sw=0.03             # 
    )
    
    # 1. Геометрия
    glider.calc_geometry_reduction()
    
    # 2. Вредное сопротивление
    glider.calc_parasite_drag()
    
    # 3. Данные профилей (Из таблиц в примере Гл. 6) 
    # Формат: (Alpha, CL, Cd) для AR=5
    root_polar_NACA4415 = [
        (-3, 0.055, 0.0055),
        (0,  0.137, 0.0075),
        (3,  0.245, 0.0128),
        (6,  0.359, 0.0210),
        (9,  0.465, 0.0330),
        (12, 0.572, 0.0482),
        (15, 0.658, 0.0650),
        (18, 0.740, 0.0855)
    ]
    
    tip_polar_NACA2R112 = [
        (-6, -0.15, 0.0048),
        (-3, -0.06, 0.0044),
        (0,   0.040, 0.0044),
        (3,   0.118, 0.0075),
        (6,   0.275, 0.0140),
        (9,   0.380, 0.0238),
        (12,  0.485, 0.0362),
        (15,  0.591, 0.0535),
        (18,  0.685, 0.0725)
    ]
    
    # Расчет аэродинамики с круткой -3 градуса
    glider.calc_aerodynamics(root_polar_NACA4415, tip_polar_NACA2R112, twist_deg=-3)
    
    # 4. Расчет оперения
    # Плечи берем примерные, исходя из длины фюзеляжа 0.3*L+2.5 ~ 7м 
    # Пусть плечо ГО = 3.8м, ВО = 4.0м
    glider.calc_stability_tails(Dh_horiz=3.8, Dh_vert=4.0)
    
    # 5. Расчет нагрузок и лонжерона
    bending_moment = glider.calc_structural_loads(load_factor_n=3.5, safety_factor=2.0)
    
    # Расчет толщины полки лонжерона высотой 15 см (как в примере Гл. 9 )
    # Фрати считает пример с моментом 850 кгм, у нас вышло расчетное больше, 
    # но проверим метод на данных из книги (850 кгм, H=15)
    print("\n--- Проверка примера лонжерона из книги (M=850, H=15) ---")
    glider.calc_spar_sizing(bending_moment_kgm=850, spar_height_cm=15)
    
    # Расчет для нашего вычисленного момента
    print(f"\n--- Расчет лонжерона для текущего планера (M={bending_moment:.0f}) ---")
    glider.calc_spar_sizing(bending_moment_kgm=bending_moment, spar_height_cm=18) # Увеличим высоту до 18 см
    
    # Построение графиков
    # glider.plot_polar() # Раскомментировать для отображения

