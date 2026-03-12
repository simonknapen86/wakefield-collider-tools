"""
authors: Daniel Downey, Simon Knapen
date: 2026-03-11
"""

import luminosity as lm
import chargino
import scalar
import higgs
import numpy as np
import os
import gzip
import re
import pandas as pd


class collider(object):
    def __init__(self, beam_type, lumidir="", 
                 ecom_max=10000, 
                 repetition_rate=5e4,
                 cain=False, 
                 recalculate_Yint=False, 
                 recalculate_dLdM_integrated=False, 
                 bin_size=50, 
                 mc_grid=np.linspace(50, 1e4, 200)):
        """Initialize the collider with a beam and luminosity.
        Args:
            beam_type (str): The primary particles being collided. Select "ee" for a gamma gamma collider.
            lumidir (str): The directory containing the luminosity spectra files.
        Optional Args:
            ebeam_max (float): The maximum energy of a single beam in GeV. If negative, it will be assumed as the last bin 
            in the luminosity spectra.
            repetition_rate (float): The number of collisions per second.
            cain (bool): Whether to use CAIN-generated luminosity spectra. Default is False, which uses WARP-X spectra.
            recalculate_Yint (bool): Whether to recalculate the Y integrated luminosity.
            recalculate_dLdM_integrated (bool): Whether to recalculate the dLdM integrated tables.
            bin_size (int): The size of the bins for integrating the 2D luminosity.
            mc_grid (np.ndarray): The grid of COM energies that was used for the Monte Carlo (madgraph) generation.
        """
        self.evToGev=1e-9
        self.kevToGeV=1e-6
        self.evToTeV=1e-12
        self.year = 3600*24*365
        self.colperyear=repetition_rate*self.year    # number of collisions per year
        self.topbinv=1e-12*1e-28                # rescale from m^-2 to pb^-1
        self.alpha   = 1/127.9340               # fine-structure constant (high energy)
        self.mZ      = 91.1876                  # Z-boson mass [GeV]
        self.mW      = 80.379                   # W-boson mass [GeV]
        self.mH      = 125.1                    # Higgs boson mass [GeV]
        self.GammaZ  = 2.411433                 # total Z width [GeV]
        self.Sw      = 0.23122                  # sin²θ_W
        self.Cw      = 1.0 - self.Sw            # cos²θ_W
        self.GevToPb = 0.389379e9               # 1 GeV⁻² → pb
        self.g = 0.6483971671950268             # coupling constant
        self.v = 246.2205690734859              # vacuum expectation value [GeV]
        if beam_type == "gg":
            self.primary_beams = "ee"
        else:    
            self.primary_beams = beam_type
        self.lumidir = lumidir
        self.cain = cain
        self.ecom_max = ecom_max
        self.EbeamMax = 0.5*ecom_max
        self.bin_size = bin_size
        self.mc_grid = mc_grid
        self.recalculate_Yint = recalculate_Yint
        self.recalculate_dLdM_integrated = recalculate_dLdM_integrated
        self.supported_processes = ['ep_xx', 'gg_xx',
                                    'ep_vvs', 'ep_vv~s', 'ee_ees', 'pp_pps', 'ep_vvss', 'ep_vv~ss',
                                    'ep_vvh', 'ep_vv~h', 'ee_eeh', 'pp_pph', 'ep_vvhh', 'ep_vv~hh', 'ee_eehh', 'pp_pphh']

        ###### beam_type validation ######
        valid_beam_types = ['ep', 'pe', 'ee']
        if self.primary_beams not in valid_beam_types:
            raise ValueError("Unsupported beam type: {}".format(self.primary_beams))

        lumi = lm.luminosity(self)

        self.lumi = lumi
        self.chargino = chargino.chargino(collider=self)
        self.scalar = scalar.scalar(collider=self)
        self.higgs = higgs.higgs(collider=self)

    def dLdM(self, initial_state):
        """
        Get the luminosity spectra for the given initial states. Reads in integrated 2d luminosity files.
        Args:
            initial_state (str): The initial state type (e.g., 'ee', 'gg', 'ep').
        Returns:
            pd.DataFrame: A DataFrame containing the luminosity spectra for the given initial states.
        """
        return self.lumi.dLdM_spectra(initial_state)

    def dLdMdY(self, initial_state, mass):
        """
        Get the luminosity rapidity for the given initial states.
        Args:
            initial_state (str): The initial state type (e.g., 'ee', 'gg', 'ep').
            mass (float): The mass of the particle.
        Returns:
            pd.DataFrame: A DataFrame containing the luminosity rapidity for the given initial states.
        """
        return self.lumi.dLdMdY_spectra(initial_state, mass)
    
    def dLdMdY_prob(self, initial_state, mass,Y0,Y1):
        """
        Get the probability for Y to be within the [Y0,Y1] for a given M for the given initial states.
        """
        return self.lumi.dLdMdY_prob[self.primary_beams+"_"+initial_state](mass,Y0,Y1)
    
    def dLdM_fun_integrated(self, initial_state,Ecom):
        return self.lumi.dLdM_fun_integrated[self.primary_beams+"_"+initial_state](Ecom)


    def get_cross_section(self, process, mass=0, ecom_max=0, step=0, ecom_table=0, sin2_gamma=0, lambda_HS=0):
        """
        Get the cross section for the given particle(ino) mass.
        Args:
            process (str): The type of process (e.g., 'ep_xx', 'gg_xx', 'ep_vvs').
            mass (float): The mass of the particle(ino).
        Optional Args:
            ecom_max (float): The maximum center of mass energy.
            step (int): The step size for center of mass energy values.
            ecom_table (list or np.ndarray): A table of center of mass energy values.
            sin2_gamma (float): The sine squared of the mixing angle for scalars.
            lambda_HS (float): The Higgs portal coupling for scalars.
        Returns:
            pd.DataFrame: A DataFrame containing the cross section for the given mass
                for all valid center of mass energies until ecom_max.
        """
        if process[-1:] == 'x':
            return self.chargino.xsec_table(self.primary_beams + '_' + process, mass, ecom_max, step, ecom_table)
        elif process[-1:] == 's':
            return self.scalar.xsec_table(self.primary_beams + '_' + process, mass, ecom_max, step, ecom_table, sin2_gamma, lambda_HS)
        elif process[-1:] == 'h':
            return self.higgs.xsec_table(self.primary_beams + '_' + process, ecom_max, step, ecom_table)
        else:
            raise ValueError("Unsupported process type: {}".format(process))


    def get_events_per_gev(self, process, mass=0, step=0, sin2_gamma=0, lambda_HS=0):
        """
        Get the number of events per GeV for the given particle mass.
        Args:
            process (str): The type of process (e.g., 'ep_xx', 'gg_xx', 'ep_vvs').
            mass (float): The mass of the particle.
        Optional Args:
            step (int): The step size for center of mass energy values.
            sin2_gamma (float): The sine squared of the mixing angle for scalars.
            lambda_HS (float): The Higgs portal coupling for scalars.
        Returns:
            pd.DataFrame: A DataFrame containing the number of events per GeV for the given mass.
        """
        if process[-1] == 'x':
            return self.chargino.nr_events_per_gev(self.primary_beams + '_' + process, mass, step)
        elif process[-1] == 's':
            return self.scalar.nr_events_per_gev(self.primary_beams + '_' + process, mass, step, sin2_gamma, lambda_HS)
        elif process[-1] == 'h':
            return self.higgs.nr_events_per_gev(self.primary_beams + '_' + process, step)
        else:
            raise ValueError("Unsupported process type: {}".format(process))

    def get_nr_events(self, process, min_mass=0, max_mass=0, step=0, sin2_gamma=0, lambda_HS=0):
        """
        Get the number of events for the given particle mass values.
        Args:
            process (str): The type of process (e.g., 'ep_xx', 'gg_xx', 'ep_vvs').
            min_mass (float): The starting mass value.
            max_mass (float): The ending mass value.
        Optional Args:
            step (int): The step size for generating mass values. Best to use a multiple of the bin size.
            sin2_gamma (float): The sine squared of the mixing angle for scalars.
            lambda_HS (float): The Higgs portal coupling for scalars.
        Returns:
            pd.DataFrame: A DataFrame containing the number of events for each mass value.
        """
        if process[-1] == 'x':
            mass_vals = self.chargino.gen_mass_values(start=min_mass, finish=max_mass, step=step)
            return self.chargino.nr_events(self.primary_beams + '_' + process, mass_vals)
        elif process[-1] == 's':
            mass_vals = self.scalar.gen_mass_values(start=min_mass, finish=max_mass, step=step, lumilabel=process)
            return self.scalar.nr_events(self.primary_beams + '_' + process, mass_vals, sin2_gamma, lambda_HS)
        elif process[-1] == 'h':
            return self.higgs.nr_events(self.primary_beams + '_' + process)
        else:
            raise ValueError("Unsupported process type: {}".format(process))
        
    def read_monte_carlo(self, directory, indicator, mass, mass_type, ecom, mid_name, first_name = 'extracted_cross_sections', last_name = '.csv', write_csv=False):
        """
        Reads Monte Carlo files from a directory and extracts cross sections, mass values, and center of mass energies.
        Args:
            directory: Directory containing the .lhe or .lhe.gz files.
            indicator: A string to filter for relevant files. Function only processes files containing this string.
            mass: A string that shows up before the mass value in the filename.
            mass_type: A string representing the type of mass (e.g., 'chargino', 'scalar'). This will change the column name in the output DataFrame.
            ecom: A string that shows up before the center of mass energy value in the filename.
            mid_name: Unique identifier for the output filename, used to differentiate between different runs or processes.
        Optional Args:
            first_name: A string to be used in the output filename.
            last_name: A string to be used in the output filename.
            write_csv: If True, writes the extracted data to a CSV file.
        Returns:
            A pandas DataFrame containing the extracted cross sections, mass values, and center of mass energies.
        """

        # Prepare lists to store results
        cross_sections = []
        mass_values = []
        energies = []

        # Regex patterns
        cross_section_pattern = re.compile(r"#\s+Integrated weight \(pb\)\s+:\s+([0-9.eE+-]+)")
        mass_pattern = re.compile(rf"{mass}_(\d+)")
        energy_pattern = re.compile(rf"{ecom}_(\d+)")
        # Check if the directory exists
        if not os.path.isdir(directory):
            raise FileNotFoundError(f"The directory {directory} does not exist.")

        # Iterate over files in the directory
        for fname in os.listdir(directory):
            if not (fname.endswith('.lhe') or fname.endswith('.lhe.gz')) or indicator not in fname:
                continue
            file_path = os.path.join(directory, fname)
            # Open file, handle .gz if needed
            if fname.endswith('.lhe.gz'):
                with gzip.open(file_path, 'rt') as f:
                    content = f.read()
            else:
                with open(file_path, 'r') as f:
                    content = f.read()
            # Find cross section
            cs_match = cross_section_pattern.search(content)
            cross_section = float(cs_match.group(1)) if cs_match else None
            # Find mass from filename
            mass_match = mass_pattern.search(fname)
            mass = int(mass_match.group(1)) if mass_match else None
            # Find center of mass energy from filename
            energy_match = energy_pattern.search(fname)
            energy = int(energy_match.group(1)) if energy_match else None

            # Only append if all values are found
            if cross_section is not None and mass is not None and energy is not None:
                cross_sections.append(cross_section)
                mass_values.append(mass)
                energies.append(energy)

        # Create a DataFrame with the results
        df = pd.DataFrame({
            'xsec': cross_sections,
            mass_type: mass_values,
            'ECOM': energies
        })
        title = first_name + "_" + mid_name + last_name
        if write_csv:
            df.to_csv(title, index=False)
        return df