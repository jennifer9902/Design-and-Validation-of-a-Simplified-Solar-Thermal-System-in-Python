#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Nov 11 20:55:32 2026

@author: jennifer
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path


#Infrastructure of Code
"""parameters for solar simulation
System Boundaries and weather
Simulation Loop"""

###Definition of the System Parameters### (based on paper (Tschopp et al., 2023)

def solar_thermal_simulation():
#1Needed parameters
    #Geographic & Time Parameters (paper: Graz data, table 1 and table 2)
    latitude = 47.047294          # Degrees North
    longitude = 15.436366         # Degrees East
    tilt = 30.0                   # Collector tilt angle in degrees
    azimuth = 180.0               # South-facing azimuth in degrees

    days_simulation = 1           # 1 day simulation
    
    #Collector Parameters 
    n_collectors = 38             # 10 + 10 + 9 + 9 collectors
    #A_c = 200
    A_c = 515.66                 # Total gross collector array area [m^2]
    eta_0 = 0.745                 # Beam optical efficiency intercept 
    a_1 = 2.067                   # First-order heat loss coefficient [W/(m^2*K)]
    a_2 = 0.009                   # Second-order heat loss coefficient [W/(m^2*K^2)]
    F_R_UL = a_1
    First_order = a_1             # Simplified first-order loss approximation [W/(m^2*K)]
    m_dot_c = 2.3                 # Representative active mass flow rate [kg/s] from figure 2c
    
    # Hypothetical Storage Tank Parameters (Assumptions)
    V_tank = 25000.0              # Tank volume [liters], we choose approx 50L/m^2 of collector area
    C_p = 4184.0                  # Specific heat capacity [J/(kg*K)] for water at room temperature
    Loss_tank = 50.0            # Baseline test as loss to surroundings
    T_tank_init = 45.0            # Initial tank temperature in C (prewarmed because already in operation)
    
    #Control Logic Parameters
    dT_on = 5.0              #Pump turns ON when T_out - T_tank >= 5°C
    dT_off = 3.0             #Pump turns OFF when T_out - T_tank <= 3°C
    
    #2Weather Data
    
    #Load csv file data and set timestamps in consideration with time zones
    
    # Weather & thermal storage setup for 2017-04-12 (CET / +01:00)
    df = pd.read_csv("FHW_ArcS__main__2017.csv", sep=";")
    df.columns = df.columns.str.strip().str.lstrip("\ufeff")
    df["timestamps"] = pd.to_datetime(df["timestamps"], utc=True)
    
    start_utc = pd.Timestamp("2017-04-12 00:00:00+01:00").tz_convert("UTC")
    end_utc = pd.Timestamp("2017-04-13 00:00:00+01:00").tz_convert("UTC")
    
    df_day = (
        df[(df["timestamps"] >= start_utc) & (df["timestamps"] < end_utc)]
        .set_index("timestamps")
        .sort_index()
        .tz_convert("Europe/Berlin")  #+01:00, so that hourly data matches local time
    )
    
    print("Columns:", df_day.columns.tolist())
    print("Shape:", df_day.shape)
    print("Non-null counts:\n", df_day[["vf", "mf__calc", "te_in", "te_out"]].notna().sum())#prints non-zero values and how many non values exist in these lists
    
    
    cols = ["rd_gti", "te_amb", "mf__calc", "te_in", "te_out"]#Convert 1-min data into  1-hour time steps for one 24-hour day (the average is take)
    df_hourly = df_day[cols].resample("1h").mean()
    
    dt = 1.0  #1 hour
    time_steps = len(df_hourly) 
    
    G_T = np.clip(df_hourly["rd_gti"].fillna(0.0).to_numpy(), 0.0, None)
    
    amb = df_hourly["te_amb"].interpolate(method="time").bfill().ffill()
    T_ambient = (amb - 273.15).to_numpy() if amb.mean() > 100 else amb.to_numpy()
    
    # Morning hour load 07:00-09:00 and evening 18:00-20:00 hour load [W]
    Q_load = np.zeros(time_steps)
    Q_load[7:9] = 20000.0
    Q_load[18:20] = 50000.0
    
       
    T_tank = np.zeros(time_steps) #arrays for simulation
    T_tank[0] = T_tank_init
    pump_status = np.zeros(time_steps)
    Q_useful = np.zeros(time_steps)
    
    print("G_T:", G_T)
    print("T_ambient:", T_ambient)



    ###Start of Simulation Loop###
    
    C_tank = V_tank * C_p  #tank heat capacity (J/K)
    step_sec = dt * 3600
    
    for i in range(1, time_steps):
        irrad = G_T[i]
        t_amb = T_ambient[i]
        t_prev = T_tank[i - 1]
        t_in = t_prev  #heat transfer fluid goes into collector directly
    
        if irrad > 0:
            eff = eta_0 - F_R_UL * (t_in - t_amb) / irrad
            if eff < 0:
                eff = 0.0
            q_pot = A_c * irrad * eff
        else:
            q_pot = 0.0
    
        #check outlet temperature to check if pump should be switched ON or OFF
        if m_dot_c > 0 and q_pot > 0:
            t_out = t_in + q_pot / (m_dot_c * C_p)
        else:
            t_out = t_in
    
        #pump on/off with tolerance range so that it doesn't switch on and off around the treshold temperature
        prev_pump = pump_status[i - 1]
        if prev_pump == 0:
            if (t_out - t_prev) >= dT_on:#if cases for on and on mechanism of pump control
                pump_status[i] = 1.0
            else:
                pump_status[i] = 0.0
        else:
            if (t_out - t_prev) <= dT_off:
                pump_status[i] = 0.0
            else:
                pump_status[i] = 1.0
    
        if pump_status[i] == 1.0 and irrad > 0:
            q_u = q_pot
        else:
            q_u = 0.0
        Q_useful[i] = q_u
    
        tank_loss = Loss_tank * (t_prev - t_amb)
        net_power = q_u - Q_load[i] - tank_loss
        T_tank[i] = t_prev + (net_power * step_sec) / C_tank

    return T_tank, T_ambient, Q_useful, Q_load, pump_status, G_T, df_hourly, m_dot_c, Loss_tank


T_tank, T_ambient, Q_useful, Q_load, pump_status, G_T, df_hourly, m_dot_c, Loss_tank = solar_thermal_simulation()

hours = np.arange(len(T_tank))

print("Final tank temp:", round(T_tank[-1], 2))
print("Useful energy kWh:", round(np.sum(Q_useful) * 1.0 / 1000.0, 2))
print("Pump on hours:", int(np.sum(pump_status)))


#4. Error calculation#
if "mf__calc" in df_hourly.columns:
    flow_sim = pump_status * m_dot_c
    flow_meas = np.array(df_hourly["mf__calc"], dtype=float)

    
    ok_flow = (~np.isnan(flow_sim)) & (~np.isnan(flow_meas))#now we filter out non-number values
    flow_sim_ok = flow_sim[ok_flow]
    flow_meas_ok = flow_meas[ok_flow]

    flow_err = flow_sim_ok - flow_meas_ok
    abs_flow_err = np.abs(flow_err)
    sq_flow_err = flow_err ** 2

    mae_flow = np.mean(abs_flow_err)
    rmse_flow = np.sqrt(np.mean(sq_flow_err))

    print("Flow MAE (kg/s):", round(mae_flow, 3), "RMSE:", round(rmse_flow, 3))


if "tp__calc" in df_hourly.columns:
    power_sim_kw = Q_useful / 1000.0
    power_meas = df_hourly["tp__calc"].to_numpy(dtype=float)

    if np.nanmax(power_meas) > 1000.0: #convert W to kW
        power_meas = power_meas / 1000.0

    ok_power = (~np.isnan(power_sim_kw)) & (~np.isnan(power_meas))
    power_sim_ok = power_sim_kw[ok_power]
    power_meas_ok = power_meas[ok_power]

    power_err = power_sim_ok - power_meas_ok
    abs_power_err = np.abs(power_err)
    sq_power_err = power_err ** 2

    mae_power = np.mean(abs_power_err)
    rmse_power = np.sqrt(np.mean(sq_power_err))

    print("Power MAE (kW):", round(mae_power, 2), "RMSE:", round(rmse_power, 2))


#Hours 0 to 23 for the 24-hour simulation on 2017-04-12

#5. Plots and Data read out:

#Irradiance plot
plt.figure(figsize=(14, 4))
plt.plot(hours, G_T, marker="o", label="rd_gti (hourly)")
if "rd_ghi" in df_hourly:
    plt.plot(hours, df_hourly["rd_ghi"], marker="x", linestyle="--", label="rd_ghi (hourly)")
plt.title("Irradiance on 2017-04-12")
plt.xlabel("Hour of day [h]")
plt.ylabel("Irradiance [W/m²]")
plt.legend()
plt.grid(True)
plt.savefig("Irradiance_plot")
plt.show()

#Thermal power vs tp__calc
q_sim_kw = Q_useful / 1000.0
plt.figure(figsize=(14, 4))
plt.plot(hours, q_sim_kw, marker="o", label="Simulated Q_useful [kW]")
if "tp__calc" in df_hourly:
    plt.plot(hours, df_hourly["tp__calc"] / 1000.0, marker="s", linestyle="--", label="Measured tp__calc [kW]")
plt.title("Simulated Thermal Power")
plt.xlabel("Hour of day [h]")
plt.ylabel("Power [kW]")
plt.legend()
plt.grid(True)
plt.savefig("Thermal_power_plot")
plt.show()

# Zoomed in thermal power: hours 12-14
h1, h2 = 12, 14
win = (hours >= h1) & (hours <= h2)
plt.figure(figsize=(8, 4))
plt.plot(hours[win], q_sim_kw[win], marker="o", label="Simulated Q_useful [kW]")
if "tp__calc" in df_hourly:
    tp_kw = (df_hourly["tp__calc"] / 1000.0).to_numpy()
    plt.plot(hours[win], tp_kw[win], marker="s", linestyle="--", label="Measured tp__calc [kW]")
plt.title(f"Thermal Power (Hours {h1}–{h2})")
plt.xlabel("Hour of day [h]")
plt.ylabel("Power [kW]")
plt.legend()
plt.grid(True)
plt.savefig("Thermal_power_window_plot.png", bbox_inches="tight")
plt.show()

#Inlet and Outlet and ambient temperatures
plt.figure(figsize=(14, 4))
plt.plot(hours, T_tank, marker="o", label="Simulated T_tank [°C]")
plt.plot(hours, T_ambient, marker="^", linestyle="--", label="Ambient T_amb [°C]")
if "te_in" in df_hourly:
    plt.plot(hours, df_hourly["te_in"] - 273.15, linestyle=":", label="Measured te_in [°C]")
if "te_out" in df_hourly:
    plt.plot(hours, df_hourly["te_out"] - 273.15, linestyle="-.", label="Measured te_out [°C]")
plt.title("Temperatures on 2017-04-12")
plt.xlabel("Hour of day [h]")
plt.ylabel("Temperature [°C]")
plt.legend()
plt.grid(True)
plt.savefig("temperature_plot")
plt.show()

#Mass flow rate
plt.figure(figsize=(8, 4))
plt.plot(hours, pump_status * m_dot_c, marker="o", label="Simulated flow [kg/s]")
if "mf__calc" in df_hourly:
    plt.plot(hours, df_hourly["mf__calc"], marker="s", linestyle="--", label="Measured mf__calc [kg/s]")
plt.title("Collector Mass Flow on 2017-04-12")
plt.xlabel("Hour of day [h]")
plt.ylabel("Mass flow [kg/s]")
plt.legend()
plt.grid(True)
plt.savefig("Pump_mass_flow_plot")
plt.show()
    
#5. Tank energy balance
loss_kw = Loss_tank * (T_tank - T_ambient) / 1000.0
plt.figure(figsize=(14, 4))
plt.plot(hours, q_sim_kw, marker="o", label="Q_useful [kW]")
plt.plot(hours, Q_load / 1000.0, marker="s", linestyle="--", label="Q_load [kW]")
plt.plot(hours, loss_kw, marker="^", linestyle=":", label="Tank heat loss [kW]")
plt.title("Tank Energy Flows on 2017-04-12")
plt.xlabel("Hour of day [h]")
plt.ylabel("Thermal power [kW]")
plt.legend()
plt.grid(True)
plt.savefig("Tank_energy_balance")
plt.show()

print("max G_T:", G_T.max(), "max Q_useful kW:", q_sim_kw.max(), "pump hours:", pump_status.sum())
print("T_tank min/max:", T_tank.min(), T_tank.max())