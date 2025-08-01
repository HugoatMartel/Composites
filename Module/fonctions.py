import numpy as np

# Critère déformation maximale
def MaxS(prop_rupt, CTp):
    """
    Paramètres d'entrée:
    - prop_rupt: vecteur des propriétés [sigma_1c, sigma_1t, sigma_2c, sigma_2t, tau_12f].
    - CTp: vecteur des contraintes dans le repère principal

    Retourne :
    - CMS: vecteur avec la valeur des critères. [σ1/σ1R, σ2/σ2R, τ12/τ12R]
    """
    SR = np.zeros(3)
    for i in range(2):
        if CTp[i] >= 0:
            SR[i] = prop_rupt[2*i]
        else:
            SR[i] = prop_rupt[2*i + 1]
    
    SR[2] = prop_rupt[4]

    ratios = np.abs(SR/CTp) # ici
    
    return ratios

# Critère de Tsai-Hill
def TsaiHill(prop_rupt, CTp):
    """
    Paramètres :
    - prop_rupt : vecteur des propriétés à la rupture [sigma_1c, sigma_1t, sigma_2c, sigma_2t, tau_12f].
    - CTp : vecteur des contraintes dans le repère principal.

    Retourne :
    - CTH : Valeur du critère de Tsai-Hill.
    """
    SR = np.zeros(3)
    for i in range(2):
        if CTp[i] >= 0:
            SR[i] = prop_rupt[2*i]
        else:
            SR[i] = prop_rupt[2*i + 1]
    
    SR[2] = prop_rupt[4]

    CTH = (CTp[0]/SR[0])**2 + (CTp[1]/SR[1])**2 - (CTp[0]*CTp[1])/SR[0]**2 + (CTp[2]/SR[2])**2
    
    return CTH

# Critère de TsaiWu
def TsaiWu(prop_rupt, CTp):
    """
    Paramètres d'entrée(s) :
    - prop_rupt : Liste ou tableau des propriétés à la rupture [sigma_1c, sigma_1t, sigma_2c, sigma_2t, tau_12f].
    - CTp : Liste ou tableau des contraintes dans le repère principal.

    Paramètres Sortie(s) :
    - CTW : Valeur du critère de Tsai-Wu.
    """
    F1 = (1/prop_rupt[1] + 1/prop_rupt[0])
    F2 = (1/prop_rupt[3] + 1/prop_rupt[2])
    F11 = -1/(prop_rupt[1] * prop_rupt[0])
    F22 = -1/(prop_rupt[3] * prop_rupt[2])
    F66 = (1/prop_rupt[4])**2
    F12_etoile = -0.5
    F12 = F12_etoile * np.sqrt(F11 * F22)

    CTW = (F1 * CTp[0] + 
           F2 * CTp[1] + 
           F11 * (CTp[0])**2 + 
           F22 * (CTp[1])**2 + 
           F66 * (CTp[2])**2 + 
           2 * F12 * CTp[0] * CTp[1])
    
    return CTW

# Matrice T
def matriceT(theta):
    """
    Créer la matrice de rotation T pour un angle donné theta en degrés.

    Paramètres:
    theta (float): Angle en degrés.

    Retourne:
    np.ndarray: Matrice de rotation T (3x3).
    """
    theta_rad = np.radians(theta)
    m = np.cos(theta_rad)
    n = np.sin(theta_rad)
    T = np.array([[m**2, n**2, 2*m*n],
                  [n**2, m**2, -2*m*n],
                  [-m*n, m*n, m**2 - n**2]])
    return T

# MatriceSbarre
def matriceSbarre(theta, prop_dick):
# Paramètres d'entrée(s) : (2) 'theta' : angle entre les deux repères.
# 'prop_dick': Propriété du matériau
# Paramètres Sortie(s) : (1) 'Sb' : Matrice Sbarre (3x3)
    T = matriceT(theta)
    s_bar = T.T @ matriceS(prop_dick) @ T
    return s_bar

# Matrice Qbarre
def matriceQbarre(theta, prop_dick):
    # Paramètres d'entrée(s) : (2) 'theta' : angle entre les deux repères.(°)
    # 'prop_dick': Propriété du matériau
    # Paramètres Sortie(s) : (1) 'Qb': Matrice Qbarre (3x3)
    s_matrix = matriceSbarre(theta, prop_dick)
    return np.linalg.inv(s_matrix)

# Matrice ABD

def matriceABD(prop_dick, theta, h):
    # Paramètres d'entrée(s) : (3) 'proprietes': vecteur des propriétés.
    # 'theta' : vecteur contenant l'angle de chacun des plis.
    # 'h' : vecteur de l'épaisseur de chacun des plis.
    # Paramètres Sortie(s) : (3)
    # 'A' Matrice [A]
    # 'B' Matrice [B]
    # 'D' Matrice [D]

    n = len(theta)
    H = n * h

    z = np.zeros(n + 1)
    z[0] = -H / 2

    for i in range(1, len(z)):
        z[i] = z[i - 1] + h

    A = np.zeros((3, 3))
    B = np.zeros((3, 3))
    D = np.zeros((3, 3))

    for i in range(n):
        Qb = matriceQbarre(theta[i], prop_dick)
        A += Qb * (z[i + 1] - z[i])
        B += Qb * (z[i + 1]**2 - z[i]**2) / 2
        D += Qb * (z[i + 1]**3 - z[i]**3) / 3

    return A, B, D

# Matrice abd

def matrice_abd(prop_dick, theta, h):
    # Paramètres d'entrée(s) : (3) 'proprietes': vecteur des propriétés.
    # 'theta' : vecteur contenant l'angle de chacun des plis.
    # 'h' : vecteur de l'épaisseur de chacun des plis.
    # Paramètres Sortie(s) : (3)
    # 'a' Matrice [a]
    # 'b' Matrice [b]
    # 'd' Matrice [d]

    A, B, D = matriceABD(prop_dick, theta, h)

    abd = np.linalg.inv(np.block([[A, B], [B, D]]))

    a = abd[0:3, 0:3]
    b = abd[0:3, 3:6]
    d = abd[3:6, 3:6]

    return a, b, d

# propequivalentes

def propequivalentes(prop_dick, theta, h):
    """
    Calculate the equivalent properties for given material properties, angles, and thicknesses.

    Parameters:
    prop_dick (list): Liste des propriétés du matériau.
    theta (list): Liste contenant l'angle de chacun des plis en degrés.
    h (float): Épaisseur de chacun des plis.

    Returns:
    np.ndarray: Propriétés équivalentes [Ex, Ey, Gxy, vxy, vyx].
    """
    n = len(theta)
    H = n * h

    a, b, d = matrice_abd(prop_dick, theta, h)

    prop_eq = np.zeros(5)

    prop_eq[0] = (a[0, 0] * H) ** -1
    prop_eq[1] = (a[1, 1] * H) ** -1
    prop_eq[2] = (a[2, 2] * H) ** -1
    prop_eq[3] = -a[0, 1] / a[0, 0]
    prop_eq[4] = -a[1, 0] / a[1, 1]

    return prop_eq

# Matrice S
def matriceS(prop_dick):
    """
    Créer la matrice de souplesse S basée sur les propriétés données.

    Paramètres:
    prop_dick (list): Liste contenant les propriétés du matériau [E1, E2, G12, nu12, nu23].

    Retourne:
    np.ndarray: Matrice de souplesse S (3x3).
    """
    E1 = prop_dick["E1"]
    E2 = prop_dick["E2"]
    G12 = prop_dick["G12"]
    nu12 = prop_dick["nu12"]
    nu23 = prop_dick["nu23"]

    S11 = 1 / E1
    S12 = -nu12 / E1
    S22 = 1 / E2
    S66 = 1 / G12
    # print(S12)

    matS = np.array([[S11, S12, 0],
                     [S12, S22, 0],
                     [0, 0, S66]])
    
    return matS

if __name__ == '__main__':
    thickness = 0.000123
    E1 = 181e9  # Pascals
    E2 = 10.0e9  # Pascals
    G12 = 6.13e9  # Pascals
    G23 = 3.43e9  # Pascals
    nu12 = 0.33
    nu13 = 0.33
    nu23 = 0.458
    alpha1 = 23.05e-6  # 1/C
    alpha2 = 23.05e-6  # 1/C
    alpha3 = 23.05e-6  # 1/C
    sigma1T = 2953e6  # Pascals
    sigma1C = -1448e6  # Pascals
    sigma2T = 85e6  # Pascals
    sigma2C = -200e6  # Pascals
    tau12F = 127e6  # Pascals
    prop_dick = {"E1": E1, "E2": E2, "G12": G12, "G23": G23, "nu12": nu12, "nu23": nu23}

    matriceSbarre(60, prop_dick)



def PTHg(theta, prop_therm, prop_hyd):
    # Paramètres d'entrée(s) : (3) 'theta' : angle entre les deux repères.
    # 'prop_therm' : Prop. therm. du matériau
    # 'prop_hyd' : Prop. hyd. du matériau.
    # Paramètres Sortie(s) : (2) 'prop_therm_g': Prop. therm., rep. global
    # 'prop_hyd_g' : Prop. hyd., rep. global 
    alpha_x = prop_therm[0] * (np.cos(np.radians(theta)) ** 2) + prop_therm[1] * (np.sin(np.radians(theta)) ** 2)
    alpha_y = prop_therm[0] * (np.sin(np.radians(theta)) ** 2) + prop_therm[1] * (np.cos(np.radians(theta)) ** 2)
    alpha_xy = 2 * (prop_therm[0] - prop_therm[1]) * np.sin(np.radians(theta)) * np.cos(np.radians(theta))
    alpha_z = prop_therm[2]

    beta_x = prop_hyd[0] * (np.cos(np.radians(theta)) ** 2) + prop_hyd[1] * (np.sin(np.radians(theta)) ** 2)
    beta_y = prop_hyd[0] * (np.sin(np.radians(theta)) ** 2) + prop_hyd[1] * (np.cos(np.radians(theta)) ** 2)
    beta_xy = 2 * (prop_hyd[0] - prop_hyd[1]) * np.sin(np.radians(theta)) * np.cos(np.radians(theta))
    beta_z = prop_hyd[2]

    prop_therm_g = [alpha_x, alpha_y, alpha_xy, alpha_z]
    prop_hyd_g = [beta_x, beta_y, beta_xy, beta_z]

    return prop_therm_g, prop_hyd_g








def PTH_strat(prop_mat, theta, h, NMhatT):
    """
    Calcul des coefficients d’expansion thermique d’un stratifié symétrique.
    Paramètres d'entrée(s) :
        'prop_mat'       : Vecteur des propriétés.
        'theta'          : Angles de chacun des plis.
        'h'              : Épaisseur d'un pli.
        'NMhatT'         : Efforts thermiques.
    Paramètres Sortie(s) :
        'prop_therm_strat' : Propriétés thermiques du stratifié.
    """
    a, b, d = matrice_abd(prop_mat, theta, h)
    prop_therm_strat = np.dot(a, NMhatT[:3])
    return prop_therm_strat


def effortsTH(prop_dick, prop_therm, prop_hyd, theta, h):
    # Paramètres d'entrée(s) : (5) 'prop_mat' : Vecteur des propriétées.
    # 'prop_therm': Prop. therm. du matériau
    # 'prop_hyd' : Prop. hyd. du matériau
    # 'theta' : Angles de chacun des plis.
    # 'h' : épaisseur d'un pli
    # Paramètres Sortie(s) : (2) 'NMhatT' : Efforts thermiques.
    # 'NMhatM' : Efforts hydriques.
    
    n = len(theta)
    H = n * h

    z = np.zeros(n + 1)
    z[0] = -H / 2

    for i in range(1, len(z)):
        z[i] = z[i - 1] + h

    NMhatT = np.zeros(6)
    NMhatM = np.zeros(6)

    for i in range(n):
        Qb = matriceQbarre(theta[i], prop_dick)
        prop_therm_g, prop_hyd_g = PTHg(theta[i], prop_therm, prop_hyd)

        NMhatT[0:3] += Qb @ prop_therm_g[0:3] * (z[i + 1] - z[i])
        NMhatT[3:6] += Qb @ prop_therm_g[0:3] * (z[i + 1]**2 - z[i]**2) / 2

        NMhatM[0:3] += Qb @ prop_hyd_g[0:3] * (z[i + 1] - z[i])
        NMhatM[3:6] += Qb @ prop_hyd_g[0:3] * (z[i + 1]**2 - z[i]**2) / 2

    return NMhatT, NMhatM




