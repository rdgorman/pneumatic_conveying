# This code contains functions for the Gorman model for calculating pressure drop of dilute phase pneumatic conveying systems. 

import numpy as np

from numba import jit
from scipy.interpolate import CubicSpline
from scipy.optimize import root, brentq, least_squares, minimize
from fluids.atmosphere import ATMOSPHERE_1976 # Use fluids version 0.1.77


import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning) 

rat_x = [1., 1.5, 2., 3., 4., 6., 8., 10., 12., 14., 16., 20.]
kL_y = [20., 14., 12., 12., 14., 17., 24., 30., 34., 38., 42., 50.]
cs = CubicSpline(rat_x, kL_y, extrapolate=True)

class Section_Pressure_Drop:
    # This class contains the pressure drop calculation methods for both dilute phase sections.
    
    global cs
    
    class Dimensionless_Numbers:
        # This class contains the calculation method for dimensionless numbers used in other methods.
        
        @staticmethod
        @jit(nopython=True)
        def Pipe_Reynolds_Number(rho_g, v_g, D, mu_g):
            # This function calculates the pipe Reynolds number.
            return rho_g * v_g * D / mu_g
        
        @staticmethod
        @jit(nopython=True)
        def Solids_Reynolds_Number(rho_g, v_r, d, mu_g):
            # This function calculates the solids Reynolds number.
            return rho_g * v_r * d / mu_g
        
        @staticmethod
        @jit(nopython=True)
        def Froude_Number(v_g, g, D):
            # This function calculates the Froude number.
            return v_g ** 2. / (g * D)
        
        @staticmethod
        @jit(nopython=True)
        def Froude_Number_Terminal(v_t, g, D):
            # This function calculates the Froude number.
            return v_t ** 2. / (g * D)
            
        @staticmethod
        @jit(nopython=True)
        def Bend_Outlet_Froude_Number(v_fao, g, D):
            # This function calculates the Froude number.
            return v_fao ** 2. / (g * D)
        
        @staticmethod
        @jit(nopython=True)
        def Solids_Loading_Ratio(m_g, m_s):
            # This function calculates the solids loading ratio.
            return m_s / m_g
            
        @staticmethod
        @jit(nopython=True)
        def Archimedes_Number(rho_g, rho_s, d, mu_g, g):
            #This function calculates the Archimedes number.
            return rho_g * (rho_s - rho_g) * g * d ** 3. / mu_g ** 2.
        
    class Iteration_Functions:
            # This class contains functions that need to be solved by iteration.
            @staticmethod
            @jit(nopython=True)
            def f_g_fun(f_g, Re, epsilon, D):
                # Function for calculating friction factor.
                fun = -2. * np.log10(epsilon / (3.7 * D) + 2.51 / (Re * (f_g) ** 0.5)) - 1. / (f_g) ** 0.5
                for f in f_g:
                    if f < 0.:
                        fun = np.array([0.])
                return fun
                
            @staticmethod
            def v_s_fun(v_s, v_g, v_t, D, g, rho_s, m_s, A_c):
                # Function for calculating solids velocity.
                rho_ds = m_s / (v_s * A_c)
                alpha = 1. - rho_ds / rho_s
                
                try:
                    for a in alpha:
                        if a < 0.:
                            fun = np.array([1000.])
                        else:
                            f_p_star = 0.117 * ((1. - a) * v_g / (g * D) ** 0.5 ) ** -1.15 * (1. - a) / a ** 3.
                            
                            interior = f_p_star * v_s ** 2. / (2. * g * D) * a ** 4.7
                            
                            if interior < 0.:
                                fun = np.array([1000.])
                            else:
                                fun = v_g - v_t * (interior) ** 0.5 - v_s
                except:
                    if alpha < 0.:
                        fun = np.array([1000.])
                    else:
                        f_p_star = 0.117 * ((1. - alpha) * v_g / (g * D) ** 0.5 ) ** -1.15 * (1. - alpha) / alpha ** 3.
                        
                        interior = f_p_star * v_s ** 2. / (2. * g * D) * alpha ** 4.7
                        
                        if interior < 0.:
                            fun = np.array([1000.])
                        else:
                            
                            fun = v_g - v_t * (interior) ** 0.5 - v_s
                            
                if v_g < 0.:
                    fun = np.array([1000.])
                return fun
                
            @staticmethod
            def v_fao_chambers_fun(v_fao, m_g, A_c, B_L, R_s, rho_g, R_g, T_g):
                # Function for calculating outlet gas velocity.
                rho_go = m_g / (v_fao * A_c)
                    
                P_B_1 = B_L * (1. + R_s) * (rho_go * v_fao ** 2.) / 2.
                P_B_2 = (rho_g - m_g / (v_fao * A_c)) * R_g * T_g
                
                return P_B_1 - P_B_2
                
            @staticmethod
            def v_fao_pan_fun(v_fao, g, D, m_g, rho_g, A_c, R_s, R_g, T_g):
                # Function for calculating outlet gas velocity.
                Fr_o = Section_Pressure_Drop.Dimensionless_Numbers.Bend_Outlet_Froude_Number(v_fao, g, D)
                rho_go = m_g / (v_fao * A_c)
                
                P_B_1 = 0.005 * R_s ** 1.49 * Fr_o **1.1182 * rho_go * v_fao ** 2. / 2.
                P_B_2 = (rho_g - m_g / (v_fao * A_c)) * R_g * T_g
                
                return P_B_1 - P_B_2
                
    class Bend_Method_Functions:
    #This class contains straight line pressure drop methods used by Schuchart.
    # This is the calculation code for Method 62 - Force balance: Raheman and Jindal (Solids velocity: Klinzing et al. Generalized):
        
        @staticmethod
        def Straight_Line_H_H(R_B, D, d, rho_g, rho_s, epsilon, mu_g, g, m_g, m_s):
            # This is the calculation code for Method 62 - Force balance: Raheman and Jindal (Solids velocity: Klinzing et al. Generalized):
                    
            # This section of code extracts the coefficients used in this method.
            a_v_s = 0.6558364442226805
            b_v_s = 1.716736738811897
            
            # This section of code calculates the gas velocity.
            A_c = D ** 2. / 4. * np.pi
            v_g = m_g / (rho_g * A_c)
            
            # This section of code calculates the terminal velocity of a particle.
            Ar = Section_Pressure_Drop.Dimensionless_Numbers.Archimedes_Number(rho_g, rho_s, d, mu_g, g)
            v_t = 0.56 * mu_g / (rho_g * d) * Ar ** 0.56
            
            # This section calculates the solids velocity.
            v_s = (v_g - v_t ** a_v_s) * D ** b_v_s
        
            # This section of code calculates the non-dimensional numbers used for this method.
            Re_p = Section_Pressure_Drop.Dimensionless_Numbers.Pipe_Reynolds_Number(rho_g, v_g, D, mu_g)
            R_s = Section_Pressure_Drop.Dimensionless_Numbers.Solids_Loading_Ratio(m_g, m_s)
            Fr = Section_Pressure_Drop.Dimensionless_Numbers.Froude_Number(v_g, g, D)
            Fr_t = Section_Pressure_Drop.Dimensionless_Numbers.Froude_Number_Terminal(v_t, g, D)
            
            if Re_p > 2320. and Re_p <= 80. * D / epsilon:
                f_g = 0.3164 / (Re_p ** 0.25)
                
            elif Re_p > 80. * D / epsilon and Re_p <= 4160. * (D / (2. * epsilon) ** 0.85): 
                f_g = root(Section_Pressure_Drop.Iteration_Functions().f_g_fun, 0.3164 / (Re_p ** 0.25), args=(Re_p, epsilon, D), method="lm").x[0]
                
            else:
                f_g = 1. / (1.74 + 2. * np.log10(D / (2. * epsilon))) ** 2.
            
            # This section calculates voidage.                    
            rho_ds = m_s / (v_s * A_c)
            alpha = 1. - rho_ds / rho_s
            
            # This section calculates the superficial gas velocity.
            v_f = alpha * v_g
            
            # This section calculates slip velocity. 
            v_r = v_f - v_s
            Re_s = Section_Pressure_Drop.Dimensionless_Numbers.Solids_Reynolds_Number(rho_g, v_r, d, mu_g)
            
            # This section calculates surface area.
            S = np.pi * D * R_B
            
            # This section calculates the impact and friction factor.
            f_p_star = 1.4 * v_t / v_s * Fr_t * -0.95 * (d / D) ** 0.7 + 1.32 * 10. ** -3. * R_s ** 1.5 + 2.12 * Fr ** -0.7 + 1.36 * 10. ** -6. * Re_s ** 0.9 - 0.024
            
            # This section calculates the solids pressure drop factor.
            f_p = f_p_star * v_s / v_g
            
            # P_g: This section of code contains pressure drop calculations due to the conveying of gas alone.                
            P_g = f_g * rho_g / 2. * v_g ** 2. / D * R_B
            
            # P_s: This section of code contains excess pressure drop calculations due to the presence of solids.
            P_s = f_p / 4. * ((1. - alpha) * rho_s * A_c) / 2. * (S * v_s) / v_g * v_s ** 2.
            
            # The total pressure drop is found next.
            P_H = P_g + P_s
            
            return P_H
        
        @staticmethod
        def Straight_Line_H_U(R_B, D, d, rho_g, rho_s, epsilon, mu_g, g, m_g, m_s):
            # This is the calculation code for Method 60 - Force balance: Raheman and Jindal (Solids velocity: Naveh et al.):
                    
            # This section of code calculates the gas velocity.
            A_c = D ** 2. / 4. * np.pi
            v_g = m_g / (rho_g * A_c)
            
            # This section of code calculates the terminal velocity of a particle.
            Ar = Section_Pressure_Drop.Dimensionless_Numbers.Archimedes_Number(rho_g, rho_s, d, mu_g, g)
            v_t = 0.56 * mu_g / (rho_g * d) * Ar ** 0.56
            
            # This section calculates the solids velocity.
            v_s = v_g * (1. - 0.02 * (Ar * (rho_s - rho_g) / rho_g * (d / D) ** 2. ) ** 0.14)
        
            # This section of code calculates the non-dimensional numbers used for this method.
            Re_p = Section_Pressure_Drop.Dimensionless_Numbers.Pipe_Reynolds_Number(rho_g, v_g, D, mu_g)
            R_s = Section_Pressure_Drop.Dimensionless_Numbers.Solids_Loading_Ratio(m_g, m_s)
            Fr = Section_Pressure_Drop.Dimensionless_Numbers.Froude_Number(v_g, g, D)
            Fr_t = Section_Pressure_Drop.Dimensionless_Numbers.Froude_Number_Terminal(v_t, g, D)
            
            if Re_p > 2320. and Re_p <= 80. * D / epsilon:
                f_g = 0.3164 / (Re_p ** 0.25)
                
            elif Re_p > 80. * D / epsilon and Re_p <= 4160. * (D / (2. * epsilon) ** 0.85): 
                f_g = root(Section_Pressure_Drop.Iteration_Functions().f_g_fun, 0.3164 / (Re_p ** 0.25), args=(Re_p, epsilon, D), method="lm").x[0]
                
            else:
                f_g = 1. / (1.74 + 2. * np.log10(D / (2. * epsilon))) ** 2.
            
            # This section calculates voidage.                    
            rho_ds = m_s / (v_s * A_c)
            alpha = 1. - rho_ds / rho_s
            
            # This section calculates the superficial gas velocity.
            v_f = alpha * v_g
            
            # This section calculates slip velocity. 
            v_r = v_f - v_s
            Re_s = Section_Pressure_Drop.Dimensionless_Numbers.Solids_Reynolds_Number(rho_g, v_r, d, mu_g)
            
            # This section calculates surface area.
            S = np.pi * D * R_B
            
            # This section calculates the impact and friction factor.
            f_p_star = 1.4 * v_t / v_s * Fr_t * -0.95 * (d / D) ** 0.7 + 1.32 * 10. ** -3. * R_s ** 1.5 + 2.12 * Fr ** -0.7 + 1.36 * 10. ** -6. * Re_s ** 0.9 - 0.024
            
            # This section calculates the solids pressure drop factor.
            f_p = f_p_star * v_s / v_g
            
            # P_g: This section of code contains pressure drop calculations due to the conveying of gas alone.                
            P_g = f_g * rho_g / 2. * v_g ** 2. / D * R_B
            
            # P_s: This section of code contains excess pressure drop calculations due to the presence of solids.
            P_s = f_p / 4. * ((1. - alpha) * rho_s * A_c) / 2. * (S * v_s) / v_g * v_s ** 2.
            
            # The total pressure drop is found next.
            P_H = P_g + P_s
            
            return P_H
        
        @staticmethod
        def Straight_Line_H_D(R_B, D, d, rho_g, rho_s, epsilon, mu_g, g, m_g, m_s):
            # This is the calculation code for Method 60 - Force balance: Raheman and Jindal (Solids velocity: Naveh et al.):
                    
            # This section of code calculates the gas velocity.
            A_c = D ** 2. / 4. * np.pi
            v_g = m_g / (rho_g * A_c)
            
            # This section of code calculates the terminal velocity of a particle.
            Ar = Section_Pressure_Drop.Dimensionless_Numbers.Archimedes_Number(rho_g, rho_s, d, mu_g, g)
            v_t = 0.56 * mu_g / (rho_g * d) * Ar ** 0.56
            
            # This section calculates the solids velocity.
            v_s = v_g * (1. - 0.02 * (Ar * (rho_s - rho_g) / rho_g * (d / D) ** 2. ) ** 0.14)
        
            # This section of code calculates the non-dimensional numbers used for this method.
            Re_p = Section_Pressure_Drop.Dimensionless_Numbers.Pipe_Reynolds_Number(rho_g, v_g, D, mu_g)
            R_s = Section_Pressure_Drop.Dimensionless_Numbers.Solids_Loading_Ratio(m_g, m_s)
            Fr = Section_Pressure_Drop.Dimensionless_Numbers.Froude_Number(v_g, g, D)
            Fr_t = Section_Pressure_Drop.Dimensionless_Numbers.Froude_Number_Terminal(v_t, g, D)
            
            if Re_p > 2320. and Re_p <= 80. * D / epsilon:
                f_g = 0.3164 / (Re_p ** 0.25)
                
            elif Re_p > 80. * D / epsilon and Re_p <= 4160. * (D / (2. * epsilon) ** 0.85): 
                f_g = root(Section_Pressure_Drop.Iteration_Functions().f_g_fun, 0.3164 / (Re_p ** 0.25), args=(Re_p, epsilon, D), method="lm").x[0]
                
            else:
                f_g = 1. / (1.74 + 2. * np.log10(D / (2. * epsilon))) ** 2.
            
            # This section calculates voidage.                    
            rho_ds = m_s / (v_s * A_c)
            alpha = 1. - rho_ds / rho_s
            
            # This section calculates the superficial gas velocity.
            v_f = alpha * v_g
            
            # This section calculates slip velocity. 
            v_r = v_f - v_s
            Re_s = Section_Pressure_Drop.Dimensionless_Numbers.Solids_Reynolds_Number(rho_g, v_r, d, mu_g)
            
            # This section calculates surface area.
            S = np.pi * D * R_B
            
            # This section calculates the impact and friction factor.
            f_p_star = 1.4 * v_t / v_s * Fr_t * -0.95 * (d / D) ** 0.7 + 1.32 * 10. ** -3. * R_s ** 1.5 + 2.12 * Fr ** -0.7 + 1.36 * 10. ** -6. * Re_s ** 0.9 - 0.024
            
            # This section calculates the solids pressure drop factor.
            f_p = f_p_star * v_s / v_g
            
            # P_g: This section of code contains pressure drop calculations due to the conveying of gas alone.                
            P_g = f_g * rho_g / 2. * v_g ** 2. / D * R_B
            
            # P_s: This section of code contains excess pressure drop calculations due to the presence of solids.
            P_s = f_p / 4. * ((1. - alpha) * rho_s * A_c) / 2. * (S * v_s) / v_g * v_s ** 2.
            
            # The total pressure drop is found next.
            P_H = P_g + P_s
            
            return P_H
        
        @staticmethod
        def Straight_Line_D_H(R_B, D, d, rho_g, rho_s, epsilon, mu_g, g, m_g, m_s):
            # This is the calculation code for Method 76 - Miscellaneous: Pfeffer et al. 2.:
            
            # This section of code calculates the gas velocity.
            A_c = D ** 2. / 4. * np.pi
            v_g = m_g / (rho_g * A_c)
            
            # This section of code calculates the non-dimensional numbers used for this method.
            
            Re_p = Section_Pressure_Drop.Dimensionless_Numbers.Pipe_Reynolds_Number(rho_g, v_g, D, mu_g)
            R_s = Section_Pressure_Drop.Dimensionless_Numbers.Solids_Loading_Ratio(m_g, m_s)
            
            if Re_p > 2320. and Re_p <= 80. * D / epsilon:
                f_g = 0.3164 / (Re_p ** 0.25)
                
            elif Re_p > 80. * D / epsilon and Re_p <= 4160. * (D / (2. * epsilon) ** 0.85): 
                f_g = root(Section_Pressure_Drop.Iteration_Functions().f_g_fun, 0.3164 / (Re_p ** 0.25), args=(Re_p, epsilon, D), method="lm").x[0]
                
            else:
                f_g = 1. / (1.74 + 2. * np.log10(D / (2. * epsilon))) ** 2.
            
            # This section calculates the volumetric flow rates.
            V_g = m_g / rho_g
            V_s = m_s / rho_s
            
            # This section calculates the mixture mean velocity.
            v_m = (V_g + V_s) / A_c
            
            # This section calculates the equivalent friction factor.
            f_m_prime = f_g * (1. + R_s) ** 0.3
            
            # The total pressure drop is found next.
            P_H = f_m_prime * R_B * rho_g * v_m ** 2. / (2. * D)
            
            return P_H
        
        @staticmethod
        def Straight_Line_U_H(R_B, D, d, rho_g, rho_s, epsilon, mu_g, g, m_g, m_s):
            # This is the calculation code for Method 76 - Miscellaneous: Pfeffer et al. 2.:
            
            # This section of code calculates the gas velocity.
            A_c = D ** 2. / 4. * np.pi
            v_g = m_g / (rho_g * A_c)
            
            # This section of code calculates the non-dimensional numbers used for this method.
            
            Re_p = Section_Pressure_Drop.Dimensionless_Numbers.Pipe_Reynolds_Number(rho_g, v_g, D, mu_g)
            R_s = Section_Pressure_Drop.Dimensionless_Numbers.Solids_Loading_Ratio(m_g, m_s)
            
            if Re_p > 2320. and Re_p <= 80. * D / epsilon:
                f_g = 0.3164 / (Re_p ** 0.25)
                
            elif Re_p > 80. * D / epsilon and Re_p <= 4160. * (D / (2. * epsilon) ** 0.85): 
                f_g = root(Section_Pressure_Drop.Iteration_Functions().f_g_fun, 0.3164 / (Re_p ** 0.25), args=(Re_p, epsilon, D), method="lm").x[0]
                
            else:
                f_g = 1. / (1.74 + 2. * np.log10(D / (2. * epsilon))) ** 2.
            
            # This section calculates the volumetric flow rates.
            V_g = m_g / rho_g
            V_s = m_s / rho_s
            
            # This section calculates the mixture mean velocity.
            v_m = (V_g + V_s) / A_c
            
            # This section calculates the equivalent friction factor.
            f_m_prime = f_g * (1. + R_s) ** 0.3
            
            # The total pressure drop is found next.
            P_H = f_m_prime * R_B * rho_g * v_m ** 2. / (2. * D)
            
            return P_H
        
    @staticmethod
    def Horizontal_Pipe_Sections(L, D, rho_g, rho_s, epsilon, mu_g, m_g, m_s):
    # This is the calculation code for Method 84 - Miscellaneous: Pfeffer et al. generalized (Solids velocity: Stevanovic et al.):
                
        # This section of code extracts the coefficients used in this method.
        n_e = 0.16030052713337806
        
        # This section of code calculates the gas velocity.
        A_c = D ** 2. / 4. * np.pi
        v_g = m_g / (rho_g * A_c)
        
        # This section of code calculates the non-dimensional numbers used for this method.
        Re_p = Section_Pressure_Drop.Dimensionless_Numbers.Pipe_Reynolds_Number(rho_g, v_g, D, mu_g)
        R_s = Section_Pressure_Drop.Dimensionless_Numbers.Solids_Loading_Ratio(m_g, m_s)
        
        if Re_p > 2320. and Re_p <= 80. * D / epsilon:
            f_g = 0.3164 / (Re_p ** 0.25)
            
        elif Re_p > 80. * D / epsilon and Re_p <= 4160. * (D / (2. * epsilon) ** 0.85):
            f_g = root(Section_Pressure_Drop.Iteration_Functions().f_g_fun, 0.3164 / (Re_p ** 0.25), args=(Re_p, epsilon, D), method="lm").x[0]
            
        else:
            f_g = 1. / (1.74 + 2. * np.log10(D / (2. * epsilon))) ** 2.
        
        # This section calculates the volumetric flow rates.
        V_g = m_g / rho_g
        V_s = m_s / rho_s
        
        # This section calculates the mixture mean velocity.
        v_m = (V_g + V_s) / A_c
        
        # This section calculates the equivalent friction factor.
        f_m_prime = f_g * (1. + R_s) ** (1. - n_e)
        
        # The total pressure drop is found next.
        P_H = f_m_prime * L * rho_g * v_m ** 2. / (2. * D)
        
        return P_H
        
    @staticmethod
    def Vertical_Upward_Pipe_Sections(L, D, rho_g, epsilon, mu_g, g, m_g, m_s):
    # This is the calculation code for Method 1 - Total pressure: Michaelides:
            
        # This section of code extracts the coefficients used in this method.
        K_p = 1.2643808831074945
        
        # This section of code calculates the gas velocity.
        A_c = D ** 2. / 4. * np.pi
        v_g = m_g / (rho_g * A_c)
        
        # This section of code calculates the non-dimensional numbers used for this method.
        Re_p = Section_Pressure_Drop.Dimensionless_Numbers.Pipe_Reynolds_Number(rho_g, v_g, D, mu_g)
        Fr = Section_Pressure_Drop.Dimensionless_Numbers.Froude_Number(v_g, g, D)
        
        if Re_p > 2320. and Re_p <= 80. * D / epsilon:
            f_g = 0.3164 / (Re_p ** 0.25)
            
        elif Re_p > 80. * D / epsilon and Re_p <= 4160. * (D / (2. * epsilon) ** 0.85): 
            f_g = root(Section_Pressure_Drop.Iteration_Functions().f_g_fun, 0.3164 / (Re_p ** 0.25), args=(Re_p, epsilon, D), method="lm").x[0]
            
        else:
            f_g = 1. / (1.74 + 2. * np.log10(D / (2. * epsilon))) ** 2.
        
        # P_g: This section of code contains pressure drop calculations due to the conveying of gas alone.
        P_g = f_g * rho_g / 2. * v_g ** 2. / D * L
        
        # P_s: This section of code contains excess pressure drop calculations due to the presence of solids.
        
        f_p = K_p * 1. / Fr ** 0.5
        
        P_s = m_s / m_g * L * rho_g * v_g ** 2. / (2. * D) * f_p
        
        # The total pressure drop is found next.
        P_V = P_g + P_s
        
        return P_V
    
    @staticmethod
    def Vertical_Downward_Pipe_Sections(L, D, rho_g, epsilon, mu_g, g, m_g, m_s):
    # This is the calculation code for Method 1 - Total pressure: Michaelides:
            
        # This section of code extracts the coefficients used in this method.
        K_p = 1.2643808831074945
        
        # This section of code calculates the gas velocity.
        A_c = D ** 2. / 4. * np.pi
        v_g = m_g / (rho_g * A_c)
        
        # This section of code calculates the non-dimensional numbers used for this method.
        Re_p = Section_Pressure_Drop.Dimensionless_Numbers.Pipe_Reynolds_Number(rho_g, v_g, D, mu_g)
        Fr = Section_Pressure_Drop.Dimensionless_Numbers.Froude_Number(v_g, g, D)
        
        if Re_p > 2320. and Re_p <= 80. * D / epsilon:
            f_g = 0.3164 / (Re_p ** 0.25)
            
        elif Re_p > 80. * D / epsilon and Re_p <= 4160. * (D / (2. * epsilon) ** 0.85): 
            f_g = root(Section_Pressure_Drop.Iteration_Functions().f_g_fun, 0.3164 / (Re_p ** 0.25), args=(Re_p, epsilon, D), method="lm").x[0]
            
        else:
            f_g = 1. / (1.74 + 2. * np.log10(D / (2. * epsilon))) ** 2.
        
        # P_g: This section of code contains pressure drop calculations due to the conveying of gas alone.
        P_g = f_g * rho_g / 2. * v_g ** 2. / D * L
        
        # P_s: This section of code contains excess pressure drop calculations due to the presence of solids.
        
        f_p = K_p * 1. / Fr ** 0.5
        
        P_s = m_s / m_g * L * rho_g * v_g ** 2. / (2. * D) * f_p
        
        # The total pressure drop is found next.
        P_V = P_g + P_s
        
        return P_V

    @staticmethod
    def Bends_H_H(R_B, D, d, rho_g, rho_s, epsilon, mu_g, g, m_g, m_s):
        # This is the calculation code for Methods 12-71 - Schuchart (All Bend Orientations):
                
        # This section of code extracts the coefficients used in this method.
        
        # This section of code calculates the gas velocity.
        A_c = D ** 2. / 4. * np.pi
        v_g = m_g / (rho_g * A_c)
        
        # This section of code calculates the non-dimensional numbers used for this method.
        Re_p = Section_Pressure_Drop.Dimensionless_Numbers.Pipe_Reynolds_Number(rho_g, v_g, D, mu_g)
        
        if Re_p > 2320. and Re_p <= 80. * D / epsilon:
            f_g = 0.3164 / (Re_p ** 0.25)
            
        elif Re_p > 80. * D / epsilon and Re_p <= 4160. * (D / (2. * epsilon) ** 0.85): 
            f_g = root(Section_Pressure_Drop.Iteration_Functions().f_g_fun, 0.3164 / (Re_p ** 0.25), args=(Re_p, epsilon, D), method="lm").x[0]
            
        else:
            f_g = 1. / (1.74 + 2. * np.log10(D / (2. * epsilon))) ** 2.
            
            
        # This section calculates the equivalent length for the bend. 
        f_T = 0.25 / (np.log10((epsilon / D) / 3.7)) ** 2.
        
        K_L = cs(R_B / D) * f_T
        
        L_eq = K_L * D / f_g
        
        # This section calculates the pressure drop due to gas.
        P_B_g = f_g * rho_g / 2. * v_g ** 2. / D * L_eq
        
        # P_g: This section of code contains pressure drop calculations in a straight pipe of R_B due to the conveying of gas alone.
        P_g = f_g * rho_g / 2. * v_g ** 2. / D * R_B
        
        # This section calculates the pressure drop due to solids in a straight pipe of length R_B.
        P_s_R_B = Section_Pressure_Drop.Bend_Method_Functions.Straight_Line_H_H(R_B, D, d, rho_g, rho_s, epsilon, mu_g, g, m_g, m_s) - P_g
        
        # This section calculates the pressure drop due to solids.
        P_B_s = 210. * (2. * R_B / D ) ** -1.15 * P_s_R_B
        
        # The total pressure drop is found next.
        P_B = P_B_g + P_B_s
        
        return P_B
    
    @staticmethod
    def Bends_H_U(R_B, D, d, rho_g, rho_s, epsilon, mu_g, g, m_g, m_s):
        # This is the calculation code for Methods 12-71 - Schuchart (All Bend Orientations):
                
        # This section of code extracts the coefficients used in this method.
        
        # This section of code calculates the gas velocity.
        A_c = D ** 2. / 4. * np.pi
        v_g = m_g / (rho_g * A_c)
        
        # This section of code calculates the non-dimensional numbers used for this method.
        Re_p = Section_Pressure_Drop.Dimensionless_Numbers.Pipe_Reynolds_Number(rho_g, v_g, D, mu_g)
        
        if Re_p > 2320. and Re_p <= 80. * D / epsilon:
            f_g = 0.3164 / (Re_p ** 0.25)
            
        elif Re_p > 80. * D / epsilon and Re_p <= 4160. * (D / (2. * epsilon) ** 0.85): 
            f_g = root(Section_Pressure_Drop.Iteration_Functions().f_g_fun, 0.3164 / (Re_p ** 0.25), args=(Re_p, epsilon, D), method="lm").x[0]
            
        else:
            f_g = 1. / (1.74 + 2. * np.log10(D / (2. * epsilon))) ** 2.
            
            
        # This section calculates the equivalent length for the bend. 
        f_T = 0.25 / (np.log10((epsilon / D) / 3.7)) ** 2.
        
        K_L = cs(R_B / D) * f_T
        
        L_eq = K_L * D / f_g
        
        # This section calculates the pressure drop due to gas.
        P_B_g = f_g * rho_g / 2. * v_g ** 2. / D * L_eq
        
        # P_g: This section of code contains pressure drop calculations in a straight pipe of R_B due to the conveying of gas alone.
        P_g = f_g * rho_g / 2. * v_g ** 2. / D * R_B
        
        # This section calculates the pressure drop due to solids in a straight pipe of length R_B.
        P_s_R_B = Section_Pressure_Drop.Bend_Method_Functions.Straight_Line_H_U(R_B, D, d, rho_g, rho_s, epsilon, mu_g, g, m_g, m_s) - P_g
        
        # This section calculates the pressure drop due to solids.
        P_B_s = 210. * (2. * R_B / D ) ** -1.15 * P_s_R_B
        
        # The total pressure drop is found next.
        P_B = P_B_g + P_B_s
        
        return P_B
    
    @staticmethod
    def Bends_H_D(R_B, D, d, rho_g, rho_s, epsilon, mu_g, g, m_g, m_s):
        # This is the calculation code for Methods 12-71 - Schuchart (All Bend Orientations):
                
        # This section of code extracts the coefficients used in this method.
        
        # This section of code calculates the gas velocity.
        A_c = D ** 2. / 4. * np.pi
        v_g = m_g / (rho_g * A_c)
        
        # This section of code calculates the non-dimensional numbers used for this method.
        Re_p = Section_Pressure_Drop.Dimensionless_Numbers.Pipe_Reynolds_Number(rho_g, v_g, D, mu_g)
        
        if Re_p > 2320. and Re_p <= 80. * D / epsilon:
            f_g = 0.3164 / (Re_p ** 0.25)
            
        elif Re_p > 80. * D / epsilon and Re_p <= 4160. * (D / (2. * epsilon) ** 0.85): 
            f_g = root(Section_Pressure_Drop.Iteration_Functions().f_g_fun, 0.3164 / (Re_p ** 0.25), args=(Re_p, epsilon, D), method="lm").x[0]
            
        else:
            f_g = 1. / (1.74 + 2. * np.log10(D / (2. * epsilon))) ** 2.
            
            
        # This section calculates the equivalent length for the bend. 
        f_T = 0.25 / (np.log10((epsilon / D) / 3.7)) ** 2.
        
        K_L = cs(R_B / D) * f_T
        
        L_eq = K_L * D / f_g
        
        # This section calculates the pressure drop due to gas.
        P_B_g = f_g * rho_g / 2. * v_g ** 2. / D * L_eq
        
        # P_g: This section of code contains pressure drop calculations in a straight pipe of R_B due to the conveying of gas alone.
        P_g = f_g * rho_g / 2. * v_g ** 2. / D * R_B
        
        # This section calculates the pressure drop due to solids in a straight pipe of length R_B.
        P_s_R_B = Section_Pressure_Drop.Bend_Method_Functions.Straight_Line_H_D(R_B, D, d, rho_g, rho_s, epsilon, mu_g, g, m_g, m_s) - P_g
        
        # This section calculates the pressure drop due to solids.
        P_B_s = 210. * (2. * R_B / D ) ** -1.15 * P_s_R_B
        
        # The total pressure drop is found next.
        P_B = P_B_g + P_B_s
        
        return P_B
    
    @staticmethod
    def Bends_U_H(R_B, D, d, rho_g, rho_s, epsilon, mu_g, g, m_g, m_s):
        # This is the calculation code for Methods 12-71 - Schuchart (All Bend Orientations):
                
        # This section of code extracts the coefficients used in this method.
        
        # This section of code calculates the gas velocity.
        A_c = D ** 2. / 4. * np.pi
        v_g = m_g / (rho_g * A_c)
        
        # This section of code calculates the non-dimensional numbers used for this method.
        Re_p = Section_Pressure_Drop.Dimensionless_Numbers.Pipe_Reynolds_Number(rho_g, v_g, D, mu_g)
        
        if Re_p > 2320. and Re_p <= 80. * D / epsilon:
            f_g = 0.3164 / (Re_p ** 0.25)
            
        elif Re_p > 80. * D / epsilon and Re_p <= 4160. * (D / (2. * epsilon) ** 0.85): 
            f_g = root(Section_Pressure_Drop.Iteration_Functions().f_g_fun, 0.3164 / (Re_p ** 0.25), args=(Re_p, epsilon, D), method="lm").x[0]
            
        else:
            f_g = 1. / (1.74 + 2. * np.log10(D / (2. * epsilon))) ** 2.
            
        # This section calculates the equivalent length for the bend. 
        f_T = 0.25 / (np.log10((epsilon / D) / 3.7)) ** 2.
        
        K_L = cs(R_B / D) * f_T
        
        L_eq = K_L * D / f_g
        
        # This section calculates the pressure drop due to gas.
        P_B_g = f_g * rho_g / 2. * v_g ** 2. / D * L_eq
        
        # P_g: This section of code contains pressure drop calculations in a straight pipe of R_B due to the conveying of gas alone.
        P_g = f_g * rho_g / 2. * v_g ** 2. / D * R_B
        
        # This section calculates the pressure drop due to solids in a straight pipe of length R_B.
        P_s_R_B = Section_Pressure_Drop.Bend_Method_Functions.Straight_Line_U_H(R_B, D, d, rho_g, rho_s, epsilon, mu_g, g, m_g, m_s) - P_g
        
        # This section calculates the pressure drop due to solids.
        P_B_s = 210. * (2. * R_B / D ) ** -1.15 * P_s_R_B
        
        # The total pressure drop is found next.
        P_B = P_B_g + P_B_s
        
        return P_B
    
    @staticmethod
    def Bends_D_H(R_B, D, d, rho_g, rho_s, epsilon, mu_g, g, m_g, m_s):
        # This is the calculation code for Methods 12-71 - Schuchart (All Bend Orientations):
                
        # This section of code extracts the coefficients used in this method.
        
        # This section of code calculates the gas velocity.
        A_c = D ** 2. / 4. * np.pi
        v_g = m_g / (rho_g * A_c)
        
        # This section of code calculates the non-dimensional numbers used for this method.
        Re_p = Section_Pressure_Drop.Dimensionless_Numbers.Pipe_Reynolds_Number(rho_g, v_g, D, mu_g)
        
        if Re_p > 2320. and Re_p <= 80. * D / epsilon:
            f_g = 0.3164 / (Re_p ** 0.25)
            
        elif Re_p > 80. * D / epsilon and Re_p <= 4160. * (D / (2. * epsilon) ** 0.85): 
            f_g = root(Section_Pressure_Drop.Iteration_Functions().f_g_fun, 0.3164 / (Re_p ** 0.25), args=(Re_p, epsilon, D), method="lm").x[0]
            
        else:
            f_g = 1. / (1.74 + 2. * np.log10(D / (2. * epsilon))) ** 2.
            
        # This section calculates the equivalent length for the bend. 
        f_T = 0.25 / (np.log10((epsilon / D) / 3.7)) ** 2.
        
        K_L = cs(R_B / D) * f_T
        
        L_eq = K_L * D / f_g
        
        # This section calculates the pressure drop due to gas.
        P_B_g = f_g * rho_g / 2. * v_g ** 2. / D * L_eq
        
        # P_g: This section of code contains pressure drop calculations in a straight pipe of R_B due to the conveying of gas alone.
        P_g = f_g * rho_g / 2. * v_g ** 2. / D * R_B
        
        # This section calculates the pressure drop due to solids in a straight pipe of length R_B.
        P_s_R_B = Section_Pressure_Drop.Bend_Method_Functions.Straight_Line_D_H(R_B, D, d, rho_g, rho_s, epsilon, mu_g, g, m_g, m_s) - P_g
        
        # This section calculates the pressure drop due to solids.
        P_B_s = 210. * (2. * R_B / D ) ** -1.15 * P_s_R_B
        
        # The total pressure drop is found next.
        P_B = P_B_g + P_B_s
        
        return P_B
    
    @staticmethod
    def Acceleration_Of_Solids(D, d, rho_g, rho_s, g, m_g, m_s, mu_g):
        # This is the calculation code for Method 9 - Mehta et al. (Solids velocity: Yang):
                
        # This section of code calculates the gas velocity.
        A_c = D ** 2. / 4. * np.pi
        v_g = m_g / (rho_g * A_c)
        
        # This section of code calculates the terminal velocity of a particle.
        Ar = Section_Pressure_Drop.Dimensionless_Numbers.Archimedes_Number(rho_g, rho_s, d, mu_g, g)
        v_t = 0.56 * mu_g / (rho_g * d) * Ar ** 0.56
        
        # This section calculates the solids velocity.
        v_s = brentq(Section_Pressure_Drop.Iteration_Functions().v_s_fun, 0.01, v_g, args=(v_g, v_t, D, g, rho_s, m_s, A_c))
        
        # This section of code calculates the solids pressure drop due to acceleration.
        P_A =  m_g * v_g / (1055. * A_c) + m_s * v_s / (527.5 * A_c)
        
        return P_A
        
    @staticmethod
    def Split(D, rho_g, m_g_1, m_s_1, m_g_2, m_s_2, R_g, T_g):
        # Method for split flow treated as two separate bends. Based on U-H bend Method 9 - Mallick with a custom found bend loss coefficient.
        
        # This section of code extracts the coefficients used in this method.
        B_L = 7.5937
        
        # This section of code calculates the gas velocity.
        A_c = D ** 2. / 4. * np.pi
        v_g_1 = m_g_1 / (rho_g * A_c)
        v_g_2 = m_g_2 / (rho_g * A_c)
        
        # This section of code calculates the non-dimensional numbers used for this method.
        R_s_1 = Section_Pressure_Drop.Dimensionless_Numbers.Solids_Loading_Ratio(m_g_1, m_s_1)
        R_s_2 = Section_Pressure_Drop.Dimensionless_Numbers.Solids_Loading_Ratio(m_g_2, m_s_2)
        
        # This section of code calculates the velocity and density at the bend outlet.
        v_fao_1 = root(Section_Pressure_Drop.Iteration_Functions().v_fao_chambers_fun, v_g_1, args=(m_g_1, A_c, B_L, R_s_1, rho_g, R_g, T_g), method="lm").x[0]
        rho_go_1 = m_g_1 / (v_fao_1 * A_c)
        
        v_fao_2 = root(Section_Pressure_Drop.Iteration_Functions().v_fao_chambers_fun, v_g_2, args=(m_g_2, A_c, B_L, R_s_2, rho_g, R_g, T_g), method="lm").x[0]
        rho_go_2 = m_g_2 / (v_fao_2 * A_c)
        
        # The total pressure drop is found next.
        P_S_1 = B_L * (1. + R_s_1) * (rho_go_1 * v_fao_1 ** 2.) / 2.
        P_S_2 = B_L * (1. + R_s_2) * (rho_go_2 * v_fao_2 ** 2.) / 2.
        
        P_S = (P_S_1, P_S_2)
        
        return P_S
        
class System_Pressure_Drop:
    # This class contains the system pressure drop calculation methods.
    def System_Solids_Flow_Solver(g, epsilon, Pipeline_Sections, d, rho_s, Gas_Type, T_g, m_g, System_Inlet_Pressure, Outlet_Pressures):
        
        # Create the initial guesses for solids feed rate and flow split.
        m_s = 0.5 # kg/s
        input_array = [m_s]
        flow_guesses_gas = [0.5 for s in Pipeline_Sections if s[2] == 'Splitter' ]
        flow_guesses_solids = [0.5 for s in Pipeline_Sections if s[2] == 'Splitter' ]
        for fg in flow_guesses_gas:
            input_array.append(fg)
        for fg in flow_guesses_solids:
            input_array.append(fg)
        
        # Run the root function to solve for flow split and solids feed rate.
        args = (g, epsilon, Pipeline_Sections, d, rho_s, m_s, Gas_Type, System_Inlet_Pressure, T_g, m_g, Outlet_Pressures)
        # type = 'Least Square'
        type = 'Minimize'
        if type == 'Least Square':
            bounds = [[], []]
            for k in range(len(input_array)):
                if k == 0:
                    bounds[0].append(0.)
                    bounds[1].append(np.inf)
                else:
                    bounds[0].append(0.)
                    bounds[1].append(1.)
                    
            solution_array = least_squares(System_Pressure_Drop.Iteration_Evaluator_Solids_Flow, input_array, args=args, bounds=bounds)
            
        else:
            bounds = []
            for k in range(len(input_array)):
                if k == 0:
                    bounds.append((0., np.inf))
                else:
                    bounds.append((0., 1.))
                    
            solution_array = minimize(System_Pressure_Drop.Iteration_Evaluator_Solids_Flow, input_array, args=args, bounds=bounds, method='Nelder-Mead')
        
        # Pull out final inlet pressure and flow splits from the root function.
        Flow_Splits_Gas_Final = []
        Flow_Splits_Solids_Final = []
        for k in range(len(solution_array['x'])):
            if k == 0:
                m_s_Final = solution_array['x'][k]
            elif k <= len(flow_guesses_gas):
                Flow_Splits_Gas_Final.append(solution_array['x'][k])
            else:
                Flow_Splits_Solids_Final.append(solution_array['x'][k])
                
        # Evaluate the solved system for section pressures.
        Section_Pressures, Path_Pressures, Penalty = System_Pressure_Drop.Pressure_Evaluator(System_Inlet_Pressure, Flow_Splits_Gas_Final, Flow_Splits_Solids_Final, g, epsilon, Pipeline_Sections, d, rho_s, m_s_Final, Gas_Type, T_g, m_g)
        
        Cost = solution_array['fun']
        
        return m_s_Final, Outlet_Pressures, Flow_Splits_Gas_Final, Flow_Splits_Solids_Final, Cost
        
    def System_Pressure_Solver(g, epsilon, Pipeline_Sections, d, rho_s, m_s, Gas_Type, T_g, m_g, Outlet_Pressures):
    
        # Create the initial guesses for system inlet pressure and flow split.
        System_Inlet_Pressure = max(Outlet_Pressures) * 1.01
        input_array = [System_Inlet_Pressure]
        flow_guesses_gas = [0.5 for s in Pipeline_Sections if s[2] == 'Splitter' ]
        flow_guesses_solids = [0.5 for s in Pipeline_Sections if s[2] == 'Splitter' ]
        for fg in flow_guesses_gas:
            input_array.append(fg)
        for fg in flow_guesses_solids:
            input_array.append(fg)
        
        # Run the root function to solve for flow split and system inlet pressures.
        args = (g, epsilon, Pipeline_Sections, d, rho_s, m_s, Gas_Type, System_Inlet_Pressure, T_g, m_g, Outlet_Pressures)
        # type = 'Least Square'
        type = 'Minimize'
        if type == 'Least Square':
            bounds = [[], []]
            for k in range(len(input_array)):
                if k == 0:
                    bounds[0].append(max(Outlet_Pressures))
                    bounds[1].append(np.inf)
                else:
                    bounds[0].append(0.)
                    bounds[1].append(1.)
                    
            solution_array = least_squares(System_Pressure_Drop.Iteration_Evaluator_Pressure, input_array, args=args, bounds=bounds)
        else:
            bounds = []
            for k in range(len(input_array)):
                if k == 0:
                    bounds.append((max(Outlet_Pressures), np.inf))
                else:
                    bounds.append((0., 1.))
                    
            solution_array = minimize(System_Pressure_Drop.Iteration_Evaluator_Pressure, input_array, args=args, bounds=bounds, method='Nelder-Mead')
        
        # Pull out final inlet pressure and flow splits from the root function.
        Flow_Splits_Gas_Final = []
        Flow_Splits_Solids_Final = []
        for k in range(len(solution_array['x'])):
            if k == 0:
                System_Inlet_Pressure_Final = solution_array['x'][k]
            elif k <= len(flow_guesses_gas):
                Flow_Splits_Gas_Final.append(solution_array['x'][k])
            else:
                Flow_Splits_Solids_Final.append(solution_array['x'][k])
        
        # Evaluate the solved system for section pressures.
        Section_Pressures, Path_Pressures, Penalty = System_Pressure_Drop.Pressure_Evaluator(System_Inlet_Pressure_Final, Flow_Splits_Gas_Final, Flow_Splits_Solids_Final, g, epsilon, Pipeline_Sections, d, rho_s, m_s, Gas_Type, T_g, m_g)
        
        Cost = solution_array['fun']
        
        return System_Inlet_Pressure_Final, Outlet_Pressures, Flow_Splits_Gas_Final, Flow_Splits_Solids_Final, Cost
        
    def Iteration_Evaluator_Solids_Flow(input_array, g, epsilon, Pipeline_Sections, d, rho_s, m_s, Gas_Type, System_Inlet_Pressure, T_g, m_g, Outlet_Pressures):
            # This function is used to minimize the difference between the desired output pressures and those calculated in order to find flow splits and solids feed rate.
            
            # This section pulls the needed data out of the input array
            Flow_Splits_Gas = []
            Flow_Splits_Solids = []
            for k, i in zip(list(range(len(input_array))), input_array):
                if k == 0:
                    m_s = i
                elif k <= (len(input_array) - 1) / 2:
                    Flow_Splits_Gas.append(i)
                else:
                    Flow_Splits_Solids.append(i)
                    
            # This calculates the section pressures for the inputted inlet pressure and flow splits.
            try:
                Section_Pressures, Path_Pressures, Penalty  = System_Pressure_Drop.Pressure_Evaluator(System_Inlet_Pressure, Flow_Splits_Gas, Flow_Splits_Solids, g, epsilon, Pipeline_Sections, d, rho_s, m_s, Gas_Type, T_g, m_g)
            except:
                return 1000000.
            
            # This section of code determines which sections are outlet sections.
            Flow_Paths = []
            [Flow_Paths.append(section[1]) for section in Pipeline_Sections if section[1] not in Flow_Paths]
            
            Max_Sections = {}
            for flow in Flow_Paths:
               Max_Sections[flow] = max([section[0] for section in Pipeline_Sections if section[1] == flow])
            
            for flow in Flow_Paths:
                if Pipeline_Sections[Max_Sections[flow]][2] ==  'Splitter':
                    del Max_Sections[flow]
            
            # This section of code finds the calculated outlet pressures.
            Calculated_Outlet_Pressures = []
            for k in list(Max_Sections.keys()):
                Calculated_Outlet_Pressures.append(Section_Pressures[Max_Sections[k] + 1])
            
            # This compares the calculated and given outlet pressures and returns the sum of the differences.
            Differences = []
            Total_Absolute_Difference = 0.
            for op, cop in zip(Outlet_Pressures, Calculated_Outlet_Pressures):
                if np.isnan(op - cop) or np.isinf(op - cop):
                    Differences.append(10000000.)
                else:
                    Differences.append(abs(op - cop))
                Total_Absolute_Difference += abs(op - cop)
                
            for k in range(len(input_array) - len(Differences)):
                Differences.append(0.)
                
            # Determine if the solution satisfies all function input conditions. If not, applies a penalty to the returned differences.
            try:
                Flow_Splits_Gas_Max = max(Flow_Splits_Gas)
                Flow_Splits_Gas_Min =  min(Flow_Splits_Gas)
                Flow_Splits_Solids_Max = max(Flow_Splits_Solids)
                Flow_Splits_Solids_Min =  min(Flow_Splits_Solids)
            except:
                Flow_Splits_Gas_Max = 0.5
                Flow_Splits_Gas_Min =  0.5
                Flow_Splits_Solids_Max = 0.5
                Flow_Splits_Solids_Min =  0.5
            
            # Determine if the solution satisfies all function input conditions. If not, applies a penalty to the returned differences.
            if len(Flow_Splits_Gas) > 0:
            
                penalty = 10000000.
                if m_s < 0. or Flow_Splits_Gas_Max > 1. or Flow_Splits_Gas_Min < 0. or Flow_Splits_Solids_Max > 1. or Flow_Splits_Solids_Min < 0.:
                    Differences = [d + penalty for d in Differences]
                
            # Determine if value is NaN or Inf and apply penalty if so.
            Differences_Value_Check = []
            for d in Differences:
                if np.isnan(d):
                    Differences_Value_Check.append(penalty)
                elif np.isinf(d):
                    Differences_Value_Check.append(penalty)
                else:
                    Differences_Value_Check.append(d)
            Differences = Differences_Value_Check
            
            return abs(sum(Differences))
    
    def Iteration_Evaluator_Pressure(input_array, g, epsilon, Pipeline_Sections, d, rho_s, m_s, Gas_Type, System_Inlet_Pressure, T_g, m_g, Outlet_Pressures):
            # This function is used to minimize the difference between the desired output pressures and those calculated in order to find flow splits and system inlet pressure.
            
            # This section pulls the needed data out of the input array
            Flow_Splits_Gas = []
            Flow_Splits_Solids = []
            for k, i in zip(list(range(len(input_array))), input_array):
                if k == 0:
                    System_Inlet_Pressure = i
                elif k <= (len(input_array) - 1) / 2:
                    Flow_Splits_Gas.append(i)
                else:
                    Flow_Splits_Solids.append(i)
                    
            # This calculates the section pressures for the inputted inlet pressure and flow splits.
            try:
                Section_Pressures, Path_Pressures, Penalty  = System_Pressure_Drop.Pressure_Evaluator(System_Inlet_Pressure, Flow_Splits_Gas, Flow_Splits_Solids, g, epsilon, Pipeline_Sections, d, rho_s, m_s, Gas_Type, T_g, m_g)
            except:
                return 1000000.
            
            # This section of code determines which sections are outlet sections.
            Flow_Paths = []
            [Flow_Paths.append(section[1]) for section in Pipeline_Sections if section[1] not in Flow_Paths]
            
            Max_Sections = {}
            for flow in Flow_Paths:
               Max_Sections[flow] = max([section[0] for section in Pipeline_Sections if section[1] == flow])
            
            for flow in Flow_Paths:
                if Pipeline_Sections[Max_Sections[flow]][2] ==  'Splitter':
                    del Max_Sections[flow]
            
            # This section of code finds the calculated outlet pressures.
            Calculated_Outlet_Pressures = []
            for k in list(Max_Sections.keys()):
                Calculated_Outlet_Pressures.append(Section_Pressures[Max_Sections[k] + 1])
            
            # This compares the calculated and given outlet pressures and returns the sum of the differences.
            Differences = []
            Total_Absolute_Difference = 0.
            for op, cop in zip(Outlet_Pressures, Calculated_Outlet_Pressures):
                if np.isnan(op - cop) or np.isinf(op - cop):
                    Differences.append(10000000.)
                else:
                    Differences.append(abs(op - cop))
                Total_Absolute_Difference += abs(op - cop)
                
            for k in range(len(input_array) - len(Differences)):
                Differences.append(0.)
            
            # Determine if the solution satisfies all function input conditions. If not, applies a penalty to the returned differences.
            try:
                Flow_Splits_Gas_Max = max(Flow_Splits_Gas)
                Flow_Splits_Gas_Min =  min(Flow_Splits_Gas)
                Flow_Splits_Solids_Max = max(Flow_Splits_Solids)
                Flow_Splits_Solids_Min =  min(Flow_Splits_Solids)
            except:
                Flow_Splits_Gas_Max = 0.5
                Flow_Splits_Gas_Min =  0.5
                Flow_Splits_Solids_Max = 0.5
                Flow_Splits_Solids_Min =  0.5
            
            
            penalty = 10000000.
            if System_Inlet_Pressure < max(Outlet_Pressures) or Flow_Splits_Gas_Max > 1. or Flow_Splits_Gas_Min < 0. or Flow_Splits_Solids_Max > 1. or Flow_Splits_Solids_Min < 0.:
                Differences = [abs(d) + penalty for d in Differences]
            
             # Determine if value is NaN or Inf and apply penalty if so.
            Differences_Value_Check = []
            for d in Differences:
                if np.isnan(d):
                    Differences_Value_Check.append(penalty)
                elif np.isinf(d):
                    Differences_Value_Check.append(penalty)
                else:
                    Differences_Value_Check.append(d)
            Differences = Differences_Value_Check
            
            if sum(Differences) > 1.E100:
                return 1.E100
                
            return sum(Differences)
            
    def Pressure_Evaluator(System_Inlet_Pressure, Flow_Splits_Gas, Flow_Splits_Solids, g, epsilon, Pipeline_Sections, d, rho_s, m_s, Gas_Type, T_g, m_g):
            # This function calculates the pressure drop for a dilute phase system given system inlet pressure and flow splits.
            
            # Import gas properties.
            if Gas_Type == 'Air':
                R_g = ATMOSPHERE_1976.R
            
            # This defines the dictionary for different flows.
            Flow_Splits_Dictionary = {}
            count = 0
            for s in Pipeline_Sections:
                if s[2] == 'Splitter':
                    Flow_Splits_Dictionary[s[0]] = count
                    count += 1
            
            # This makes a list of the flow paths in the pipeline.
            Flow_Paths = list(range(1 + len([s for s in Pipeline_Sections if s[2] == 'Splitter' ]) * 2))
            Flows = [(m_g, m_s)]
            Flows_Dictionary = {0: 0}
            
            Path_Pressures = [[] for k in Flow_Paths]
                
            # This code finds pressure drop for each pipe section.         
            Section_Pressures = [System_Inlet_Pressure]
            Path_Pressures[0].append(System_Inlet_Pressure)
            
            Penalty = False
            for section in Pipeline_Sections:
                section_number = section[0]
                flow_path = section[1]
                section_type = section[2]
                orientation = section[3]
                L_c = section[4]
                D = section[5]
                
                path_flows = Flows[Flows_Dictionary[flow_path]]
                m_g = path_flows[0]
                m_s = path_flows[1]
                
                P_i = Path_Pressures[flow_path][-1]

                # This section of code calculates the inlet gas properties for the section.
                if P_i > 0. and not np.iscomplex(P_i):
                    if Gas_Type == 'Air':
                        rho_g = ATMOSPHERE_1976.density(T_g, P_i)
                        mu_g = ATMOSPHERE_1976.viscosity(T_g)
                        
                    # This section of code calculates the pressure drop due to solids acceleration in the first section of the system.
                    if section_number == 0:
                        Pd_additional = Section_Pressure_Drop.Acceleration_Of_Solids(D, d, rho_g, rho_s, g, m_g, m_s, mu_g)
                    else:
                        Pd_additional = 0.
                        
                    if section_type == 'Horizontal':
                        Pd = Section_Pressure_Drop.Horizontal_Pipe_Sections(L_c, D, rho_g, rho_s, epsilon, mu_g, m_g, m_s)
                        
                    elif section_type == 'Vertical':
                        if orientation == 'Upward':
                            Pd = Section_Pressure_Drop.Vertical_Upward_Pipe_Sections(L_c, D, rho_g, epsilon, mu_g, g, m_g, m_s)
                            
                        elif orientation == 'Downward':
                            Pd = Section_Pressure_Drop.Vertical_Downward_Pipe_Sections(L_c, D, rho_g, epsilon, mu_g, g, m_g, m_s)
                            
                        else:
                            print('Invalid orientation for section {}'.format(section_number))
                            sys.exit()
                            
                    elif section_type == 'Bend':
                        bend_inlet, bend_outlet = orientation.split('-')
                        if bend_inlet in ['N', 'E', 'S', 'W'] and bend_outlet in ['N', 'E', 'S', 'W']:
                            Pd = Section_Pressure_Drop.Bends_H_H(L_c, D, d, rho_g, rho_s, epsilon, mu_g, g, m_g, m_s)
                        elif bend_inlet in ['N', 'E', 'S', 'W'] and bend_outlet == 'U':
                            Pd = Section_Pressure_Drop.Bends_H_U(L_c, D, d, rho_g, rho_s, epsilon, mu_g, g, m_g, m_s)
                        elif bend_inlet in ['N', 'E', 'S', 'W'] and bend_outlet == 'D':
                            Pd = Section_Pressure_Drop.Bends_H_D(L_c, D, d, rho_g, rho_s, epsilon, mu_g, g, m_g, m_s)
                        elif bend_inlet == 'U':
                            Pd = Section_Pressure_Drop.Bends_U_H(L_c, D, d, rho_g, rho_s, epsilon, mu_g, g, m_g, m_s)
                        elif bend_inlet == 'D':
                            Pd = Section_Pressure_Drop.Bends_D_H(L_c, D, d, rho_g, rho_s, epsilon, mu_g, g, m_g, m_s)
                            
                    elif section_type == 'Splitter':
                        Gas_Split = Flow_Splits_Gas[Flow_Splits_Dictionary[section_number]]
                        Solids_Split = Flow_Splits_Solids[Flow_Splits_Dictionary[section_number]]
                        
                        m_g_1 = m_g * Gas_Split
                        m_s_1 = m_s * Solids_Split
                        m_g_2 = m_g * (1. - Gas_Split)
                        m_s_2 = m_s * (1. - Solids_Split)
                            
                        Pd = Section_Pressure_Drop.Split(D, rho_g, m_g_1, m_s_1, m_g_2, m_s_2, R_g, T_g)
                            
                        inlet_path = flow_path
                        outlet_path_1 = section[5]
                        outlet_path_2 = section[6]
                        
                        Flows.append((m_g_1, m_s_1))
                        Flows.append((m_g_2, m_s_2))
                        
                        Flows_Dictionary[outlet_path_1] = len(Flows) - 2
                        Flows_Dictionary[outlet_path_2] = len(Flows) - 1
                        
                        Path_Pressures[outlet_path_1].append(P_i - Pd[0] - Pd_additional)
                        Path_Pressures[outlet_path_2].append(P_i - Pd[1] - Pd_additional)
                        
                        Pd = sum(Pd) / 2.
                    
                    Section_Pressures.append(P_i - Pd - Pd_additional)
                    if section_type != 'Splitter':
                        Path_Pressures[flow_path].append(P_i - Pd - Pd_additional)
                    
                    if Pd > 1000000.:
                        Penalty = True
                    elif Pd < 0.:
                        Penalty = True
                    
                    if Pd_additional > 1000000.:
                        Penalty = True
                    elif Pd_additional < 0.:
                        Penalty = True
                    
                else:
                    Section_Pressures.append(Section_Pressures[-1])
                    
                    if section_type == 'Splitter':
                        inlet_path = flow_path
                        outlet_path_1 = section[5]
                        outlet_path_2 = section[6]
                        
                        Flows.append((m_g * Flow_Splits_Gas[Flow_Splits_Dictionary[section_number]], m_s * Flow_Splits_Solids[Flow_Splits_Dictionary[section_number]]))
                        Flows.append((m_g * (1. - Flow_Splits_Gas[Flow_Splits_Dictionary[section_number]]), m_s * (1. - Flow_Splits_Solids[Flow_Splits_Dictionary[section_number]])))
                        
                        Flows_Dictionary[outlet_path_1] = len(Flows) - 2
                        Flows_Dictionary[outlet_path_2] = len(Flows) - 1
                        
                        Path_Pressures[outlet_path_1].append(Section_Pressures[-1])
                        Path_Pressures[outlet_path_2].append(Section_Pressures[-1])
                    
                    if section_type != 'Splitter':
                        Path_Pressures[flow_path].append(Section_Pressures[-1])
                        
            return Section_Pressures, Path_Pressures, Penalty
        
