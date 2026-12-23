Getting started
---------------

Let's say you want to study a EPR cw spectrum, first you will like to load the data and see, what are it's resonant fields and the peak to peak distance (Hpp). To do that process you can use the :doc:`Seek` function by calling

>>> import epraya as epr
>>> B,spc=epr.Seek()

This will open a new window (like the one below), where you can see the spectrum, its first and second integral and the base line options. This base line is defined adjust the spectrum with x axis and be comparable with the simulations.


.. image:: /_static/Seek1.png
   :alt: Plot of the spectrum of the Seek function
   :align: center
   


Other variables are the window lenght and the polyorder (polynomial order) of the Savitzky–Golay filter that is applied to the data, the prominence of the peaks in the first integral, use as reference to find the resonant fields.

After loading the data and filtred the spectrum, it may be a good idea to compare it with the theoretical one. To do this, you might know some properties of the spin system, for example, that it has a electronic spin of 3/2, a g factor of 2.003 and (from the Seek function) a peak to peak distance of around 70 mT. 

Because you make the measurement also know that the sample was in powder form, that you take 4096 points from 100 mT to 600 mT, that the frecuency of the radiation was 9.43 GHz and the sample was at 80 K. With that information, using the containers :doc:`Ham <Hval>` and :doc:`Exp <Eco>`, for the hamiltonian and experimental information, respectly, you can simulate the theorical spectrum using the :doc:`Powder` like this:

>>> import epraya as epr
>>> Ham, Exp, Vary = epr.Start()
>>> Ham.S = 3/2
>>> Ham.g = [2.003,2.003,2.003]
>>> Ham.Hpp = [0, 70]
>>> Exp.Points = 4096
>>> Exp.Freq = 9.43
>>> Exp.Frange = [100,600]
>>> Exp.Temperature = 80
>>> B1,spc1 = epr.Powder(Ham,Exp)

.. image:: /_static/pow1.png
   :alt: Plot of the powder function
   :align: center
   
Having both simulated and experimental spectrums, they won't match in general (of course), so you might have to fit the parameters using some method. In this case, you can use the implemented functions :doc:`Nelder-Mead <Nelder>`, :doc:`Genetic algorithm <Genio>`, :doc:`Metropolis <Metro>` and :doc:`Least squares <LSquare>`, calling them directly or using the wrap function :doc:`Fitting`.

But, how do you vary the values? This is where the container :doc:`Vary <Eva>` is relevant for the process. It follows the same logic of the :doc:`Ham <Hval>`, however saves the ranges to change the parameters. For example, if you want to change the g factor to fit the data, it will be:

>>> Vary.g=[1.5,2.5,1.5,2.5,1.5,2.5]
>>> epr.Fitting(Ham,Exp,Vary,spc)

.. image:: /_static/fit3.png
   :alt: Plot of the fitting function
   :align: center
   
After starting the process and finding the values that correspond to the experimental data, you can make other analysis of the data, like seeing the temperature variation with :doc:`Termal`, the angle dependance :doc:`Nrotate` or more, using the functions in the :doc:`special` category.

Distributions of parameters (strain)
------------------------------------

In a real sample the parameters change a little from one center to another, and the lines get a width that depends on the orientation and on the transition. This is described with ``gStrain``, ``DStrain`` (D and E, in MHz) and ``AStrain`` (in MHz), that are the full widths at half maximum of independent gaussian distributions around the values of the container. The width of ``Hpp`` is added to them:

>>> Ham, Exp, Vary = epr.Start()
>>> Ham.S = 1
>>> Ham.g = [2.0,2.0,2.0]
>>> Ham.D = [800,80]
>>> Ham.DStrain = [100,33]
>>> Ham.Hpp = [1,0]
>>> Exp.Freq = 9.5
>>> Exp.Frange = [290,390]
>>> B1,spc1 = epr.Powder(Ham,Exp)

The number of values in ``gStrain`` and ``AStrain`` is the number of independent distributions: three for x, y and z, two for the perpendicular and parallel values, and one for the whole tensor. The calculation is of first order, so the distributions must be narrow compared with the changes in the levels: near an anticrossing, or for a transition that doesn't change with the parameter at first order, it is better to average several simulations. The field range must include the lines, since the resonances outside of it are not calculated. The strains work in :doc:`Powder`, :doc:`Eresonant`, :doc:`Mulpol`, :doc:`Music` and :doc:`Spectre`, and the fitting functions of NumPy keep them fixed. They are not available in the JAX functions.

The JAX alternative
-------------------

The EPRAYA package comes with a implementation in the JAX proyect to take advantage of GPUs speed in calculations. The structure is the same that the one described above, but with a change in the names of the functions (added a J):

>>> import epraya as epr
>>> Ham, Exp, Vary = epr.Jstart()
>>> Ham.S = 3/2
>>> Ham.g = [2.003,2.003,2.003]
>>> Ham.Hpp = [0, 70]
>>> Exp.Points = 4096
>>> Exp.Freq = 9.43
>>> Exp.Frange = [100,600]
>>> Exp.Temperature = 80
>>> B1,spc1 = epr.JPowder(Ham,Exp)

   
In the current version, none of the fitting functions are implemented with JAX, except for a ADAM algorithm implementation :doc:`Briggs`. For more details and how to use, see :doc:`Jax implementation <jax_impl>`.
