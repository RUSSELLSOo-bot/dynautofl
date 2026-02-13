#problem e1

import numpy as np 
import pandas as pd
import matplotlib.pyplot as plt 

df = pd.read_csv("cd_vs_re_lookup_grid.csv")
Re = df["Re"].to_numpy()
Cd = df["Cd"].to_numpy()

D = 0.061 # m
m=0.21 # kg 
p=1.225 #kg/m^3
mu = 18.27e-6 #Pa*s


def compute_term_vel (Cdguess):
    """
    args: guessed Cd value 

    returns: the terminal velocity 

    """

    return np.sqrt((2*m*9.81)/(p*Cdguess*np.pi*(D/2)**2))

def look_up_Re (Cdguess):

    """
    args: guessed cd value

    returns: physically accurate velocity

    """

    return np.interp(Cdguess, Cd, Re)

def fixed_point_iteration(Cd_initial=0.4, tolerance=0.10, max_iterations=100):
    """
    find terminal velocity and corresponding Cd/Re using fixed point iteration
    args: cdguess
          tolerance percentage 
          maximum number of iterations


    Returns: (velocity, Re, Cd)
    """
    Cd_guess = Cd_initial
    
    for i in range(max_iterations):
        v = compute_term_vel(Cd_guess)
        Re_computed = (p * v * D) / mu
        
        Cd_new = np.interp(Re_computed, Re, Cd)
        
        # Check convergence
        if abs(Cd_new - Cd_guess) < (tolerance * Cd_new):
            return v, Re_computed, Cd_new
        
        Cd_guess = Cd_new
    
    print(f"Did not converge after {max_iterations} iterations")
    return v, Re_computed, Cd_new

def plot_results(Re_calc, Cd_calc):
    """
    Plot the raw data and overlay the calculated point
    
    args: Re_calc - calculated Reynolds number
          Cd_calc - calculated drag coefficient
    """
    # Load raw data
    df_raw = pd.read_csv("cd_vs_re_digitized_raw.csv")
    Re_raw = df_raw["Re"].to_numpy()
    Cd_raw = df_raw["Cd"].to_numpy()
    
    # Create plot
    plt.figure(figsize=(10, 6))
    plt.plot(Re_raw, Cd_raw, 'b-', linewidth=1, label='Raw Data')
    plt.plot(Re_calc, Cd_calc, 'ro', markersize=10, label=f'Calculated Point\n(Re={Re_calc:.0f}, Cd={Cd_calc:.4f})')
    
    plt.xscale('log')
    plt.xlabel('Reynolds Number (Re)', fontsize=12)
    plt.ylabel('Drag Coefficient (Cd)', fontsize=12)
    plt.title('Drag Coefficient vs Reynolds Number', fontsize=14)
    plt.grid(True, alpha=0.3, which='both')
    plt.legend(fontsize=10)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    velocity, Re_final, Cd_final = fixed_point_iteration()
    print(f"Terminal Velocity: {velocity:.4f} m/s")
    print(f"Reynolds Number: {Re_final:.2f}")
    print(f"Drag Coefficient: {Cd_final:.4f}")
    
    # Plot the results
    plot_results(Re_final, Cd_final)