"""
author: Daniel Downey
date: 2026-03-11
"""
import numpy as np
import pandas as pd
import scipy as sp

class chargino(object):

    def __init__(self, collider):
        self.lumi = collider.lumi
        self.alpha = collider.alpha
        self.mZ = collider.mZ
        self.GammaZ = collider.GammaZ
        self.Sw = collider.Sw
        self.Cw = collider.Cw
        self.GEV2_TO_PB = collider.GevToPb
        self.bin_size = collider.bin_size

    def cross_section_ep_xx(self, ecom, mchi, num_points=500):
        """
        Cross-section σ for
            e⁺e⁻ → χ̃₁⁺ χ̃₁⁻
        "Chargino pair production in e⁺e⁻ collisions"
        S. Y. Choi, A. Djouadi, H. Dreiner, J. Kalinowski, and P. M. Zerwas, Eur. Phys. J. C7, 123 (1999) arXiv:9806279 [hep-ph]
        Equation 17

        Parameters
        ----------
        ecom    : float or np.ndarray
            centre-of-mass energy √s  [GeV]
        mchi    : float or np.ndarray
            chargino mass m_{χ̃₁}      [GeV]

        Returns
        ----------
        σ       : Cross section value (in picobarns)
        """
        ecom = np.asarray(ecom)
        mchi = np.asarray(mchi)
        s = ecom**2
        b = np.sqrt(np.clip(1.0 - 4.0 * mchi**2 / s, 0, None))
        A = (self.Sw**2 - 1.5*self.Sw + 0.5) / (self.Cw * self.Sw)
        Delta = s - self.mZ**2
        denom = Delta**2 + (self.mZ*self.GammaZ)**2
        Q1_val = (1
                  + (A - 1) * s * Delta / denom
                  + 0.5*(1 + A**2) * s**2 / denom)
        prefactor = np.pi * self.alpha**2 / (2.0 * s)
        cos_theta = np.linspace(-1, 1, num_points)
        # Broadcasting shapes for vectorization
        b = np.atleast_1d(b)
        Q1_val = np.atleast_1d(Q1_val)
        prefactor = np.atleast_1d(prefactor)
        # Prepare meshgrid for integration
        b_grid, ct_grid = np.meshgrid(b, cos_theta, indexing='ij')
        Q1_grid = Q1_val[..., np.newaxis]
        pref_grid = prefactor[..., np.newaxis]
        ang_factor = b_grid * Q1_grid * (2.0 - b_grid**2 + b_grid**2 * ct_grid**2)
        xs = pref_grid * ang_factor
        sigma = sp.integrate.simpson(xs, cos_theta, axis=1)
        sigma = sigma * self.GEV2_TO_PB
        if sigma.size == 1:
            return float(sigma)
        return sigma

    def cross_section_gg_xx(self, ecom, mchi):
        """
        Cross-section σ for
            γγ → χ̃₁⁺ χ̃₁⁻
        "Chargino Production and Decay in Photon-Photon-Collisions"
        T. Mayer, C. Blöchinger, F. Franke and H. Fraas, Eur. Phys. J. C 27 (2003) 135 arXiv:0209108 [hep-ph]
        Equation 44
        
        Parameters
        ----------
        ecom    : float or np.ndarray
            centre-of-mass energy √s  [GeV]
        mchi    : float or np.ndarray
            chargino mass m_{χ̃₁}      [GeV]

        Returns
        ----------
        σ       : Cross section value (in picobarns)
        """
        ecom = np.asarray(ecom)
        mchi = np.asarray(mchi)
        E = ecom / 2.0
        q = np.sqrt(np.maximum(E**2 - mchi**2, 0))
        prefactor = (np.pi * self.alpha**2) / E**6
        with np.errstate(divide='ignore', invalid='ignore'):
            log_term = np.where(q > 0, np.log((E + q) / mchi), 0.0)
        bracket1 = mchi**2 * (2 * E**2 - mchi**2) + 2 * E**4
        bracket2 = -E * q * (mchi**2 + E**2)
        sigma = prefactor * (bracket1 * log_term + bracket2)
        sigma = np.where(E > mchi, sigma, 0.0)
        sigma_pb = sigma * self.GEV2_TO_PB
        if sigma_pb.size == 1:
            return float(sigma_pb)
        return sigma_pb

    def weight_ideal(self, df, lumilabel):
        """
        Helper function to calculate event weights for nr_events_per_gev.
        Assume that the detector is ideal, meaning it detects all events.

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame containing the cross section and center of mass energy values for a specific chargino mass.
        lumilabel : str
            Luminosity label that indicates the initial state and process.

        Returns
        ----------
        df : pd.DataFrame
            DataFrame with an additional column 'events_per_GeV_<lumilabel>' containing
            the number of events per GeV for the given luminosity label.
        """
        lumilabel_mod = '_'.join(lumilabel.split('_')[:-1])
        dLdM_fun = self.lumi.dLdM_fun[lumilabel_mod]
        weights = dLdM_fun(df["ECOM"].values) * df["xsec"].values
        df['events_per_GeV_'+lumilabel] = weights
        return df

    # SK: make it so it eats table of ecom, ecom_max and step then obsolete

    def xsec_table(self, process, mchi, ecom_max, step, ecom_table):
        """
        Generate a DataFrame containing the cross section values for a range of center-of-mass energies
        for a given chargino mass (χ).
        
        Parameters
        ----------
        process : str
            Luminosity label that indicates the initial state and process.
        mchi : float
            Mass of the chargino χ [GeV].
        ecom_max : float
            Maximum center-of-mass energy [GeV]. If 0 or negative, uses the collider's maximum energy.
        step : int
            Step size for center-of-mass energy values. If 0, uses the collider's bin size.

        Returns
        ----------
        df : pd.DataFrame
            DataFrame containing the center-of-mass energy, cross section values for a specific chargino mass.
        """
        if isinstance(ecom_table, (np.ndarray, list)) and len(ecom_table) > 0:
            ecom_values = ecom_table
        else:
            if ecom_max == 0 or ecom_max < 0:
                ecom_max = self.lumi.ecom_max
            bins = step if step != 0 else 1 # Change default from 1 if you like
            binsize = int(((ecom_max-(2 * mchi))/bins)+1)
            ecom_values = np.linspace(2 * mchi, ecom_max, binsize)
        if mchi == 0:
            raise ValueError("Value of mchi must be greater than 0.")
        if process.endswith('ep_xx'):
            xsec_values = self.cross_section_ep_xx(ecom_values, mchi)
        elif process.endswith('gg_xx'):
            xsec_values = self.cross_section_gg_xx(ecom_values, mchi)
        else:
            raise ValueError("Unsupported process type: {}".format(process))
        df = pd.DataFrame({'ECOM': ecom_values, 'xsec': xsec_values, 'mchi': mchi})
        return df

    def nr_events_per_gev(self, process, mchi, step):
        """
        Calculate the number of events per GeV for a given chargino mass and luminosity label.

        Parameters
        ----------
        process : str
            Luminosity label that indicates the initial state and process.
        mchi : float
            Mass of the chargino χ [GeV].
        step : int
            Step size for center-of-mass energy values. If 0, uses the collider's bin size.
        
        Returns
        ----------
        df : pd.DataFrame
            DataFrame with an additional column 'events_per_GeV_<lumilabel>' containing
            the number of events per GeV for the given luminosity label.
        """
        df = self.xsec_table(process, mchi, ecom_max=0, step=step, ecom_table=[])
        df2 = df.copy()
        ll_split = process.split('_')
        proccess_symmetry = '_'.join(ll_split[:-2] + [ll_split[-2][::-1], ll_split[-1]])
        self.weight_ideal(df, process)
        if proccess_symmetry != process:
            df_2 = self.weight_ideal(df2, proccess_symmetry)
            df['events_per_GeV_' + process] = df['events_per_GeV_' + process] + df_2['events_per_GeV_' + proccess_symmetry]
        return df

    def nr_events(self, process, mchi_vals):
        """
        Calculate the number of events for a range of chargino masses.

        Parameters
        ----------
        lumilabel : str
            Luminosity label that indicates the initial state and process.
        mchi_vals : list or np.ndarray
            List or array of chargino masses [GeV].

        Returns
        ----------
        df : pd.DataFrame
            DataFrame containing the number of events for each chargino mass value.
        """
        mchi_vals = np.asarray(mchi_vals)
        results = []
        for mchi in mchi_vals:
            df = self.nr_events_per_gev(process, mchi, step=0)
            integral = self.lumi.integrate_dLdM(df, process)
            results.append({'mchi': mchi, 'nr_events_' + process: integral})
        return pd.DataFrame(results)

    def gen_mass_values(self, start=0, finish=0, step=50):
        """
        Helper function to generate a range of chargino masses for nr_events.

        Parameters
        ----------
        start : float, optional
            Starting mass value [GeV]. Default is 0.
        finish : float, optional
            Ending mass value [GeV].
        step : int, optional
            Step size for generating mass values. Best to use a multiple of the bin size. Default is 50.
        
        Returns
        ----------
        mchi_vals : np.ndarray
            Array of chargino masses [GeV] generated from start to finish with the specified step size
        """
        if finish == 0:
            finish = self.lumi.ecom_max / 2.0
        elif finish > self.lumi.ecom_max / 2.0:
            print(f"Warning: finish value {finish} is greater than ecom_max/2 ({self.lumi.ecom_max / 2.0}). Setting finish to ecom_max/2.")
            finish = self.lumi.ecom_max / 2.0
        elif finish < start:
            print(f"Warning: finish value {finish} is less than start value {start}. Setting finish to ecom_max/2.")
            finish = self.lumi.ecom_max / 2.0
        if start < 0:
            print(f"Warning: start value {start} is less than 0. Setting start to 0.")
            start = 0
        if step == 0:
            step = 50
        elif step < 0:
            step = -step
        mchi_vals = np.arange(start, finish + 1, step)
        return mchi_vals