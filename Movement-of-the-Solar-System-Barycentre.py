
import datetime
import spiceypy
import numpy as np
import pandas as pd

# Loading SPICE kernels 
spiceypy.furnsh('kernel_meta.txt')


# Setting initial time in UTC.
INIT_TIME_UTC = datetime.datetime(year=2000, month=1, day=1, \
                                  hour=0, minute=0, second=0)

# Adding  number of days
DELTA_DAYS = 10000
END_TIME_UTC = INIT_TIME_UTC + datetime.timedelta(days=DELTA_DAYS)

# Converting datetime objects to strings
INIT_TIME_UTC_STR = INIT_TIME_UTC.strftime('%Y-%m-%dT%H:%M:%S')
END_TIME_UTC_STR = END_TIME_UTC.strftime('%Y-%m-%dT%H:%M:%S')

# Printing the starting/end times
print('Init time in UTC: %s' % INIT_TIME_UTC_STR)
print('End time in UTC: %s\n' % END_TIME_UTC_STR)

# Converting to Ephemeris Time and Create a numpy array that covers a time interval in delta = 1 day step
INIT_TIME_ET = spiceypy.utc2et(INIT_TIME_UTC_STR)
END_TIME_ET = spiceypy.utc2et(END_TIME_UTC_STR)
TIME_INTERVAL_ET = np.linspace(INIT_TIME_ET, END_TIME_ET, DELTA_DAYS)



_, RADII_SUN = spiceypy.bodvcd(bodyid=10, item='RADII', maxn=3)

RADIUS_SUN = RADII_SUN[0]


#%%

# computed parameters stored in a pandas
solar_system_df = pd.DataFrame()
solar_system_df.loc[:, 'ET'] = TIME_INTERVAL_ET
solar_system_df.loc[:, 'UTC'] = \
    solar_system_df['ET'].apply(lambda x: spiceypy.et2datetime(et=x).date())


solar_system_df.loc[:, 'POS_SSB_WRT_SUN'] = \
    solar_system_df['ET'].apply(lambda x: spiceypy.spkgps(targ=0, \
                                                          et=x, \
                                                          ref='ECLIPJ2000', \
                                                          obs=10)[0])

# scaling the SSB position vector 
solar_system_df.loc[:, 'POS_SSB_WRT_SUN_SCALED'] = \
    solar_system_df['POS_SSB_WRT_SUN'].apply(lambda x: x / RADIUS_SUN)
    
solar_system_df.loc[:, 'SSB_WRT_SUN_SCALED_DIST'] = \
    solar_system_df['POS_SSB_WRT_SUN_SCALED'].apply(lambda x: \
                                                    spiceypy.vnorm(x))
        

# Import the matplotlib library
from matplotlib import pyplot as plt

fig, ax = plt.subplots(figsize=(12,8))

# Plotting the distance between the Sun and the SSB
ax.plot(solar_system_df['UTC'], solar_system_df['SSB_WRT_SUN_SCALED_DIST'], \
        color='tab:blue')
ax.set_xlabel('Date in UTC')
ax.set_ylabel('SSB Dist. in Sun Radii', color='tab:blue')
ax.tick_params(axis='y', labelcolor='tab:blue')


ax.set_xlim(min(solar_system_df['UTC']), max(solar_system_df['UTC']))
ax.set_ylim(0, 2)
ax.grid(axis='x', linestyle='dashed', alpha=0.5)
plt.savefig('SSB2SUN_DISTANCE.png', dpi=300)
      

# Additionally, we want to compute the position vector of all outer gas planets
naif_id_dict = {'JUP': 5, \
                'SAT': 6, \
                'URA': 7, \
                'NEP': 8}
for planets_name_key in naif_id_dict:
    
    planet_pos_col = 'POS_%s_WRT_SUN' % planets_name_key
    planet_angle_col = 'PHASE_ANGLE_SUN_%s2SSB' % planets_name_key
    
    # Geting the corresponding NAIF ID of the planet's barycentre
    planet_id = naif_id_dict[planets_name_key]
    
    # Computing the planet's position as seen from the Sun.
    solar_system_df.loc[:, planet_pos_col] = \
        solar_system_df['ET'].apply(lambda x: \
                                    spiceypy.spkgps(targ=planet_id, \
                                                    et=x, \
                                                    ref='ECLIPJ2000', \
                                                    obs=10)[0])

    
    solar_system_df.loc[:, planet_angle_col] = \
        solar_system_df.apply(lambda x: \
                              np.degrees(spiceypy.vsep(x[planet_pos_col], \
                                                       x['POS_SSB_WRT_SUN'])),\
                              axis=1)

#%%

# verifying the function vsep and compute the phase angle between the SSB and Jupiter 

COMP_ANGLE = lambda vec1, vec2: np.arccos(np.dot(vec1, vec2) \
                                          / (np.linalg.norm(vec1) \
                                             * np.linalg.norm(vec2)))

print('Phase angle between the SSB and Jupiter as seen from the Sun (first ' \
      'array entry, lambda function): %s' % \
      np.degrees(COMP_ANGLE(solar_system_df['POS_SSB_WRT_SUN'].iloc[0], \
                            solar_system_df['POS_JUP_WRT_SUN'].iloc[0])))
    
   
print('Phase angle between the SSB and Jupiter as seen from the Sun (first ' \
      'array entry, SPICE vsep function): %s' % \
      np.degrees(spiceypy.vsep(solar_system_df['POS_SSB_WRT_SUN'].iloc[0], \
                               solar_system_df['POS_JUP_WRT_SUN'].iloc[0])))


fig, (ax1, ax2, ax3, ax4) = plt.subplots(4,1, sharex=True, figsize=(8,20))
for ax_f, planet_abr, planet_name in zip([ax1, ax2, ax3, ax4], \
                                         ['JUP', 'SAT', 'URA', 'NEP'], \
                                         ['Jupiter', 'Saturn', 'Uranus', \
                                          'Neptune']):

    
    ax_f.set_title(planet_name, color='tab:orange')
    
    ax_f.plot(solar_system_df['UTC'], \
              solar_system_df['SSB_WRT_SUN_SCALED_DIST'], \
              color='tab:blue')
        

    ax_f.set_ylabel('SSB Dist. in Sun Radii', color='tab:blue')
    ax_f.tick_params(axis='y', labelcolor='tab:blue')

  
    ax_f.set_xlim(min(solar_system_df['UTC']), max(solar_system_df['UTC']))
    ax_f.set_ylim(0, 2)

     ax_f_add = ax_f.twinx()

    # Plotting the phase angle between the SSB and planet as seen from the Sun
    ax_f_add.plot(solar_system_df['UTC'], \
                  solar_system_df['PHASE_ANGLE_SUN_%s2SSB' % planet_abr], \
                  color='tab:orange', \
                  linestyle='-')


    ax_f_add.set_ylabel('Planet ph. ang. in deg', color='tab:orange')
    ax_f_add.tick_params(axis='y', labelcolor='tab:orange')

   
    ax_f_add.invert_yaxis()
    ax_f_add.set_ylim(180, 0)

  
    ax_f.grid(axis='x', linestyle='dashed', alpha=0.5)



ax4.set_xlabel('Date in UTC')
fig.tight_layout()
plt.subplots_adjust(hspace=0.2)
plt.savefig('PLANETS_SUN_SSB_PHASE_ANGLE.png', dpi=300)
