import io
import numpy as np
import scipy as sci
import scipy.constants as scic
import scipy.integrate as scii
import scipy.signal as scs
import scipy.constants as scc
from functools import cmp_to_key
from scipy.interpolate import CubicSpline as cubichers
from typing import Union, Any, List
from dataclasses import dataclass, replace
from dataclasses import field as dcfield
import matplotlib.pyplot as plt
from ipywidgets import interact, widgets, Label
from ipywidgets import VBox, interactive_output, IntSlider,fixed, IntText, Dropdown, RadioButtons,interact_manual, Layout, Button, FloatText,Output, HBox
from IPython.display import display, Image
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, FigureCanvasAgg
from matplotlib.backends.backend_tkagg import NavigationToolbar2Tk
from matplotlib.ticker import FormatStrFormatter,EngFormatter
from pandas import DataFrame, concat, read_csv
import warnings
from copy import deepcopy
from numba import njit
from functools import partial
from scipy.optimize import least_squares as leasts
from scipy.stats import linregress
import concurrent.futures
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits
import re
from itertools import product as iterproduct
from .base_ham import *
from .base_plot import *
from .base_rotate import *


@njit
def Lorentzp(field,Int,rfield,Hpp):
    '''
    Defines the lorentzian profile of the spectrum, using the resonant fields and calculated intensities.
    
    Parameters
    ----------
    
    field : np.array
        Array of the field values of the spectrum.
    Int : np.array
        Array of the intensity calculated in the *field* values 
    rfield : np.array
        List of the resonant fields of the system.
    Hpp : float
        Peak to peak distance in mT.
    
    Returns
    -------
    
    espec : np.array
        EPR spectrum
    
    Example
    -------
    .. code-block:: python
       
       import matplotlib.pyplot as plt
       import epraya as epr
       import numpy as np
       Ham,Exp,_=epr.Start()
       Ham.Hpp=[0,20]
       Exp.Frange=[200,500]
       Exp.Points=2000
       fieldr=np.linspace(Exp.Frange[0],Exp.Frange[1],Exp.Points)
       mu=350
       sigma=50
       rsonant=[300,350,320]
       inten=np.random.normal(mu,sigma,len(rsonant))
       spc=epr.Lorentzp(fieldr,inten,rsonant,Ham.Hpp[1])

       plt.plot(fieldr,spc)
       plt.grid()
       plt.show()    
       
    .. image:: /_static/lorentz.png
       :alt: Plot of the Lorentzp function
       :align: center
    '''
    espec=np.zeros(len(field),dtype=float)
    gamma=np.sqrt(3.0)*Hpp
    gamma2=gamma/2.0
    for wq in range(len(Int)):
        for we in range(len(field)):
            dif=field[we]-rfield[wq]
            espec[we]+=(-Int[wq]*dif*gamma/np.pi)/((dif**2+gamma2**2)**2)
    return espec

@njit
def Gaussp(field,Int,rfield,Hpp):
    '''
    Defines the gaussian profile of the spectrum, using the resonant fields and calculated intensities.
    
    Parameters
    ----------
    
    field : np.array
        Array of the field values of the spectrum.
    Int : np.array
        Array of the intensity calculated in the *field* values 
    rfield : np.array
        List of the resonant fields of the system.
    Hpp : float
        Peak to peak distance in mT.
    
    Returns
    -------
    
    espec : np.array
        EPR spectrum
    
    Example
    -------
    .. code-block:: python
       
       import matplotlib.pyplot as plt
       import epraya as epr
       import numpy as np
       Ham,Exp,_=epr.Start()
       Ham.Hpp=[20,0]
       Exp.Frange=[200,500]
       Exp.Points=2000
       fieldr=np.linspace(Exp.Frange[0],Exp.Frange[1],Exp.Points)
       mu=350
       sigma=50
       rsonant=[300,350,320]
       inten=np.random.normal(mu,sigma,len(rsonant))
       spc=epr.Gaussp(fieldr,inten,rsonant,Ham.Hpp[0])

       plt.plot(fieldr,spc)
       plt.grid()
       plt.show()  
    .. image:: /_static/gauss.png
       :alt: Plot of the Gaussp function
       :align: center
    '''

    espec=np.zeros(len(field),dtype=float)
    gamma=np.sqrt(np.log(2.0)/2.0)*Hpp
    ymax=np.sqrt(np.log(2.0)/np.pi)*(1/gamma)
    for wq in range(len(Int)):
        for we in range(len(field)):
            dif=field[we]-rfield[wq]
            espec[we]+=((-Int[wq]*ymax*2.0*np.log(2.0)*dif)/gamma**2)*np.exp(-np.log(2.0)*dif**2/gamma**2)
    return espec

@njit
def Voigtp(field,Int,rfield,Hpp,eta):
    '''
    Determinates the voigtian profile of the spectrum as a lineal combination of gaussian and lorentzian profiles.
    
    Parameters
    ----------
    
    field : np.array
        Array of the field values of the spectrum.
    Int : np.array
        Array of the intensity calculated in the *field* values.
    rfield : np.array
        List of the resonant fields of the system.
    Hpp : list
        Peak to peak distance in mT, for gaussian and lorentzian profiles.
    eta : float
        Percentage of the voigitan profile that corresponds to a lorentzian profile, from 0 to 1.
    
    Returns
    -------
    
    espec : np.array
        EPR spectrum
    
    Example
    -------
    .. code-block:: python
    
       import matplotlib.pyplot as plt
       import epraya as epr
       import numpy as np

       Ham,Exp,_=epr.Start()
       Ham.Hpp=np.array([10,20])
       Ham.eta=0.5
       Exp.Frange=[200,500]
       Exp.Points=2000

       fieldr=np.linspace(Exp.Frange[0],Exp.Frange[1],Exp.Points)
       mu,sigma=350,50
       rsonant=np.array([300,350,320])
       inten=np.random.normal(mu,sigma,len(rsonant))

       spc=epr.Voigtp(fieldr,inten,rsonant,Ham.Hpp,Ham.eta)
       plt.plot(fieldr,spc)
       plt.grid()
       plt.show()
       
    .. image:: /_static/voigt.png
       :alt: Plot of the Voigtp function
       :align: center
    '''
    if eta==0:
      return Gaussp(field,Int,rfield,Hpp[0])
    elif eta==1:
      return Lorentzp(field,Int,rfield,Hpp[1])
    elif Hpp[1]==0.0:
      return Gaussp(field,Int,rfield,Hpp[0])
    elif Hpp[0]==0.0:
      return Lorentzp(field,Int,rfield,Hpp[1])
    else:
      Hppl=Hpp[1]
      Hppg=Hpp[0]
      espec=np.zeros(len(field),dtype=float)
      gammal=np.sqrt(3.0)*Hppl
      gamma2l=gammal/2.0
      gammag=np.sqrt(np.log(2.0)/2.0)*Hppg
      ymaxg=np.sqrt(np.log(2.0)/np.pi)*(1/gammag)
      for wq in range(len(Int)):
          for we in range(len(field)):
              dif=field[we]-rfield[wq]
              lor=(-Int[wq]*dif*gammal/np.pi)/((dif**2+gamma2l**2)**2)
              gas=((-Int[wq]*ymaxg*2.0*np.log(2.0)*dif)/gammag**2)*np.exp(-np.log(2.0)*dif**2/gammag**2)
              espec[we]+=(lor*eta)+((1-eta)*gas)
      return espec

def Voigtconv(sketch,dB,Hpp,widths=None):
    '''
    Determinates the voigtian profile of the spectrum by convolution using dB as step of field.
    
    Parameters
    ----------

    sketch : np.array
        Initial sketch of the spectrum. With strains, one sketch (row) for each value of widths.
    dB : float
		Differential of field for convolution.
    Hpp : list
        Peak to peak distance in mT, for gaussian and lorentzian profiles.
    widths : np.array
        Standard deviations in mT of the gaussian lines due to the strains, added to those of Hpp.
    
    Returns
    -------

    espec : np.array
        EPR spectrum
    
    '''
    n=sketch.shape[-1]
    npad=2*n
    k=2*np.pi*np.arange(npad//2+1)/(npad*dB)
    H=(1j*k)*np.exp(-0.5*((Hpp[0]/2.0)*k)**2-(np.sqrt(3.0)/2.0*Hpp[1])*np.abs(k))
    F=np.fft.rfft(sketch,n=npad)
    if widths is not None:
        F=np.sum(F*np.exp(-0.5*(widths[:,np.newaxis]*k)**2),axis=0)
    return np.fft.irfft(F*H,n=npad)[:n]/dB

#Find energy values in function of field
def Padaptarray(espac,h1,hx,hy,hz,nx,ny,nz):
    '''
    Constructs the Zeeman hamiltonian, adds it to the complete one and finds the energy values and eigenvectors.
    
    Parameters
    ----------
    
    espac : np.array
        Array with the values of the magnetic field.
    h1 : np.array
        Hamiltonian matrix that contains all no Zeeman interactions.
    hx : np.array
        Hamiltonian matrix of the Zeeman interaction in the x direction.
    hy : np.array
        Hamiltonian matrix of the Zeeman interaction in the y direction.
    hz : np.array
        Hamiltonian matrix of the Zeeman interaction in the z direction.
    nx : float
        Weight coefficient for the interaction in the x direction.
    ny : float
        Weight coefficient for the interaction in the y direction.
    nz : float
        Weight coefficient for the interaction in the z direction.
        
    Returns
    -------
    
    Elist : np.array
        Array of the energy values of the hamiltonian.
    Vlist : np.array
        Array of the eigenvectors of the hamiltonian.
    h2 : np.array
        Total Zeeman interaction matrix.
    '''
    h2=nx*hx+ny*hy+nz*hz
    h3=h1[np.newaxis,:,:]+h2[np.newaxis,:,:]*espac[:,np.newaxis,np.newaxis]
    Elist,Vlist=np.linalg.eigh(h3)
    return Elist,Vlist,h2

# Takes into account the possibility of crossing in the energies, then makes an approximation with
# the eigenvectors change, that will be "close" from each other, if the field difference is low
def Pretrack(Enegria,Vector):
    '''
    Organize the eigenvectors and energies to relate them with the quantum numbers of the system, taking as references the values at high field.
    
    Parameters
    ----------
    
    Enegria : np.array
        Array of the energy values of the hamiltonian.
    Vector : np.array
        Array of the eigenvectors of the hamiltonian.
    
    Returns
    -------
    
    Enegria : np.array
        Array of the sorted energy values of the hamiltonian.
    Vector : np.array
        Array of the sorted eigenvectors of the hamiltonian.
    '''
    for i in range(Enegria.shape[0]-2,-1,-1):
        oncevals,oncevecs=Enegria[i+1],Vector[i+1]
        actvals,actvecs=Enegria[i],Vector[i]
        novovals,novovecs=Hungorder(oncevals,oncevecs,actvals,actvecs)
        Enegria[i],Vector[i]=novovals,novovecs
    return np.array(Enegria),np.array(Vector)

# Makes the approximation by the assigment problem solution
def Hungorder(onevals,onevecs,actvals,actvecs):
    '''
    Solves the assigment problem with the J-V method implemented in scipy, to organize the eigenvectors and energies of the hamiltonian and relate them with the quantum numbers.
    
    Parameters
    ----------
    
    onevlas : np.array 
        Array of the next point (i+1) energy values of the hamiltonian.
    onevecs : np.array
        Array of the next point (i+1) eigenvectors of the hamiltonian.
    actvals : np.array
        Array of the point (i) energy values of the hamiltonian.
    actvecs : np.array
        Array of the point (i) eigenvectors of the hamiltonian.
    Returns
    -------
    actvals[novo] : np.array
        Sorted energy value of the hamiltonian.
    actvecs[:,novo] : np.array
        Sorted eigenvectors of the hamiltonian.
    '''
    supermatrix=np.abs(np.dot(onevecs.conj().T,actvecs))
    cost=1-supermatrix
    Edif=np.abs(onevals[:,None]-actvals[None,:])
    max=np.max(Edif)
    if max>0:
        coste=Edif/max
    else:
        coste=0
    cost=cost+0.1*coste
    #Minimaze cost to find the right configuration
    rowidx,colidx=sci.optimize.linear_sum_assignment(cost)
    novo=colidx[np.argsort(rowidx)]
    return actvals[novo],actvecs[:,novo]

def Formatfra(val):
    #Change format for fractions
    if np.isclose(val,0.0):
        return "0"
    if np.isclose(abs(val%1),0.5):
        num=int(2*val)
        return f"{num}/2"
    return f"{int(val)}" if val.is_integer() else f"{val:.1f}"

def Getlabel(basisidx,slit,nlit,llit,L,I):
    '''
    Creates the state ket for the energy level, using the quantum numbers.
    
    Parameters
    ----------
    
    basisidx : float
        Indicates the quantum number of the system.
    slit : np.array
        List of the spin quantum numbers.
    nlit : np.array
        List of the nuclear spin quantum numbers.
    llit : np.array
        List of the angular momentum quantum numbers.
        
    Returns
    -------
    
    output : str
        Ket with the corresponding quantum numbers.
        
    '''
    ms=Formatfra(slit[basisidx])
    mi=Formatfra(nlit[basisidx])
    ml=Formatfra(llit[basisidx])
    if L!=0:
        if I!=0:
            return f"|{ms},{mi},{ml}⟩"
        else:
            return f"|{ms},{ml}⟩"
    else:
        if I!=0:
            return f"|{ms},{mi}⟩"
        else:
            return f"|{ms}⟩"

@njit
def Boltfactor(Eghz,di,dj,Temp):
    '''
    Calculates the Boltzmann distribution for the intensity, using states *di* and *dj* and their related energies.
    
    Parameters
    ----------
    
    Eghz : float
        Approximated energy value of hamiltonian.
    di : float
        State di of the system.
    dj : float
        State dj of the system.
    Temp : float
        Temperature of the system.
    
    Returns
    -------
    popui-popuj : np.array
        Temperature dependent Boltzmann distribution.
    
    '''
    if Temp<=0:
        return 1.0
    h=scc.h
    kb=scc.k
    conver=1e9*h # Provisional conversion value
    Ej=Eghz*conver
    beta=1.0/(kb*Temp)
    Emin=np.min(Ej)
    boltz=np.exp(-beta*(Ej-Emin))
    Z=np.sum(boltz)
    popui=boltz[di]/Z
    popuj=boltz[dj]/Z
    return np.abs(popui-popuj)

def Octants(Exp,Ham=None):
    '''
    Octants of the hemisphere needed for the powder average. The spectrum has D2h symmetry in the laboratory axes only if all
    interaction tensors are diagonal there and the Stevens terms have q>=0 and even; one off-diagonal type leaves a monoclinic
    axis (two octants) and any other case needs the four octants.
    
    Parameters
    ----------
    
    Exp : Class or list
        Container (or list of containers) with the experimental conditions.
    Ham : Class or list
        Container (or list of containers) with the Hamiltonian parameters, used for the Stevens terms and the full (3,3) tensors.
    
    Returns
    -------
    signs : list
        Signs (x,y,z) of the octants.
    '''
    Exps=list(getattr(Exp,'Mexp',Exp if isinstance(Exp,(list,tuple)) else [Exp]))
    Hams=list(getattr(Ham,'Mulham',Ham if isinstance(Ham,(list,tuple)) else [Ham]))
    off={'xy':False,'xz':False,'yz':False}
    probe=np.diag([1.0,2.0,4.0])
    rotated=False
    for num,ex in enumerate(Exps):
        ha=Hams[num] if num<len(Hams) else Hams[0]
        M=np.asarray(Rotationmat(ex),dtype=float)
        rotated=rotated or not np.allclose(M,np.eye(3))
        for fr,name in ((ex.gframe,'g'),(ex.Aframe,'A'),(ex.Dframe,'D'),(ex.Qframe,'Q')):
            fr=np.asarray(fr,dtype=float)
            R=np.asarray(Rotmatrix(fr[0],fr[1],fr[2]),dtype=float)@M
            tensors=[probe]
            if name in ('g','A') and np.ndim(getattr(ha,name,0.0))==2:      # full (3,3) tensor
                full=np.asarray(getattr(ha,name),dtype=float)
                tensors.append(full/max(np.abs(full).max(),1e-300))
            for T in tensors:
                T=R.T@T@R
                off['xy']|=bool(max(abs(T[0,1]),abs(T[1,0]))>1e-6)
                off['xz']|=bool(max(abs(T[0,2]),abs(T[2,0]))>1e-6)
                off['yz']|=bool(max(abs(T[1,2]),abs(T[2,1]))>1e-6)
    for ha in Hams:
        if ha is None:
            continue
        for k,name in ((2,'Bk2'),(4,'Bk4'),(6,'Bk6')):
            for q,v in zip(range(k,-k-1,-1),np.asarray(getattr(ha,name),dtype=float)):
                if v==0:
                    continue
                if rotated:
                    off={'xy':True,'xz':True,'yz':True}
                elif q<0:
                    off['yz' if q%2 else 'xy']=True
                elif q%2:
                    off['xz']=True
    n=sum(off.values())
    if n==0:
        return [np.array([1,1,1])]
    if n==1:
        return [np.array([1,1,1]),np.array([1,-1,1]) if off['yz'] else np.array([-1,1,1])]
    return [np.array([1,1,1]),np.array([-1,1,1]),np.array([1,-1,1]),np.array([-1,-1,1])]

# Creates a plane where the triangle is created and then expanded to the surface of a
#1 radius sphere, with a correction parameter of weight (solid angle projection)
def Delaunay(Exp,M=70,Ham=None):
    '''
    Implementation of a modificated version of the SOPHE method, in which all possible orientations of the system are represented as points over the surface of a radius 1 sphere, that can be divided pendending of the symmetries from the system. The points over the surface can be adapted using the Delaunay triangulation to a triangular grid of lenght *M*, with a weight for every triangle that counts for it's contribution in the spectrum.
    
    Parameters
    ----------
    
    Exp : Class
        Container with the experimental conditions of the system.
    
    M : int
        Number of segments that compose the grid.
    
    Ham : Class
        Container with the Hamiltonian parameters. Its Stevens terms are considered to choose the octants of the grid.
        
    Returns
    -------
    uvectors[:,0] : np.array
        Vectors (points in the grid) to consider in the calculation of the spectrum in the x direction.
    
    uvectors[:,1] : np.array
        Vectors (points in the grid) to consider in the calculation of the spectrum in the y direction.
        
    uvectors[:,2] : np.array
        Vectors (points in the grid) to consider in the calculation of the spectrum in the z direction.
        
    uweight : np.array
        Normalized value of the weight of the points to evaluate it's contribution to the spectrum.
    
    hulk : array_like
        Smaller convex poligon tha contains all the points require for the simulation.
    '''
    ij=[]
    vectors=[]
    weights=[]
    for i in range(M+1):
        for j in range(M+1-i):
            k=M-j-i
            R=np.sqrt(i**2+j**2+k**2)
            if R==0:
                continue
            vectors.append([i/R,j/R,k/R])
            weights.append(1/(R**3))
            #Saves the grid coordinates
            ij.append([i,j])
    vectors=np.asarray(vectors)
    weights=np.asarray(weights)
    ij=np.asarray(ij)
    #Makes the triangulation in the 2D space
    imap={(i,j): n for n,(i,j) in enumerate(map(tuple,ij))}
    tris=[]
    for i in range(M):
        for j in range(M-i):
            tris.append([imap[(i,j)],imap[(i+1,j)],imap[(i,j+1)]])
            if j<M-i-1:
                tris.append([imap[(i+1,j)],imap[(i+1,j+1)],imap[(i,j+1)]])
    lsimplices=np.array(tris)
    #Octants required by the symmetry of all the interactions
    signs=Octants(Exp,Ham)
    avector=[]
    aweight=[]
    atris=[]
    N=len(vectors)
    for octidx,s in enumerate(signs):
        avector.append(vectors*s)
        aweight.append(weights)
        atris.append(lsimplices+octidx*N)
    avector=np.vstack(avector)
    aweight=np.concatenate(aweight)
    atris=np.vstack(atris)
    #Eliminate the frontier values
    uvectors,idx,inverse=np.unique(np.round(avector,6),axis=0,return_index=True,return_inverse=True)
    uweight=aweight[idx]
    uweight=uweight/np.sum(uweight)
    # Maps the trianglesof delaunay
    hulk=inverse[atris]
    #Eliminate degenerated trinagles
    mask=(hulk[:,0]!=hulk[:,1])&(hulk[:,1]!=hulk[:,2])&(hulk[:,0]!=hulk[:,2])
    hulk=hulk[mask]
    return uvectors[:,0],uvectors[:,1],uvectors[:,2],uweight,hulk

@njit
def Nresinaw(Blist,Blist2,Elist,Vlist,dim,Freq,isx,isy,isz,nx,ny,nz,Tem,h2,gst,gze):
    '''
    Same calculation of Nresina, returning also the identity of each resonance and its width due to the strains.
    
    Parameters
    ----------
    
    Blist,...,h2 :
        See Nresina.
    gst : np.array
        Derivatives of the hamiltonian that do not depend on the field, first output of Strainops.
    gze : np.array
        Derivatives proportional to the field, second output of Strainops, already multiplied by the direction of the field.
        
    Returns
    -------
    resfield : list
        List of the resonant fields of the system.
    intensy : list
        List of the intensity of the spectrum, evaluated in the resonant fields.
    labels : list
        Identity of each resonance: pair of levels, number of resonances of the pair and position among them. The same resonance has the same value in neighbour orientations.
    widths : list
        Standard deviations in mT of the gaussian lines due to the strains.
    '''

    resfield=[]
    intensy=[]
    labels=[]
    widths=[]
    Bstart=Blist2[0]
    dB2=(Blist2[-1]-Blist2[0])/(len(Blist2)-1)
    for i in range(dim):
        for j in range(i+1,dim):
            diffv=np.abs(Elist[:,j]-Elist[:,i])-Freq
            first=len(resfield)
            for k in range(len(diffv)-1):
                if (diffv[k]*diffv[k+1]<=0.0) and (diffv[k]!=diffv[k+1]):
                    dEk=diffv[k]
                    dEk1=diffv[k+1]
                    t=-dEk/(dEk1-dEk)
                    res=Blist[k]+(t*(Blist[k+1]-Blist[k]))
                    if res>Blist[0]+2:
                        #Interpolate for intensities
                        ic=int((res-Bstart)/dB2)
                        if ic>=len(Blist2)-1:
                            ic=len(Blist2)-2
                        tc=(res-Blist2[ic])/dB2
                        vi0=np.ascontiguousarray(Vlist[ic,:,i])
                        vi1=np.ascontiguousarray(Vlist[ic+1,:,i])
                        vj0=np.ascontiguousarray(Vlist[ic,:,j])
                        vj1=np.ascontiguousarray(Vlist[ic+1,:,j])
                        vik=(1.0-tc)*vi0+tc*vi1
                        vjk=(1.0-tc)*vj0+tc*vj1
                        vik=vik/np.linalg.norm(vik)
                        vjk=vjk/np.linalg.norm(vjk)
                        #Probability definition and interpolation
                        Tx=np.dot(vjk.conj().T,np.dot(isx,vik))
                        Ty=np.dot(vjk.conj().T,np.dot(isy,vik))
                        Tz=np.dot(vjk.conj().T,np.dot(isz,vik))
                        M2=np.abs(Tx)**2+np.abs(Ty)**2+np.abs(Tz)**2
                        #Part that is parallel to B
                        Mn=nx*Tx+ny*Ty+nz*Tz
                        prob=M2-np.abs(Mn)**2
                        #Frecuency to field
                        dert=np.real(np.dot(np.conj(vik),np.dot(h2,vik)))
                        izrt=np.real(np.dot(np.conj(vjk),np.dot(h2,vjk)))
                        gma=np.abs(izrt-dert)
                        if gma<1e-6:
                            gma=1e-6
                        gema=1.0/gma
                        Energz=(1.0-t)*Elist[k]+t*Elist[k+1]
                        boltzman=Boltfactor(Energz,i,j,Tem)
                        resfield.append(res)
                        intensy.append(prob*boltzman*gema)
                        #First order width due to the strains
                        var=0.0
                        for p in range(gst.shape[0]):
                            var+=np.real(np.dot(np.conj(vjk),np.dot(gst[p],vjk))-np.dot(np.conj(vik),np.dot(gst[p],vik)))**2
                        for p in range(gze.shape[0]):
                            var+=(res*np.real(np.dot(np.conj(vjk),np.dot(gze[p],vjk))-np.dot(np.conj(vik),np.dot(gze[p],vik))))**2
                        widths.append(gema*np.sqrt(var))
            #Identity: pair of levels, number of resonances of the pair and position among them
            total=len(resfield)-first
            for k in range(total):
                labels.append(((i*dim+j)*1000+total)*1000+k)
    return resfield,intensy,labels,widths

@njit
def Nresina(Blist,Blist2,Elist,Vlist,dim,Freq,isx,isy,isz,nx,ny,nz,Tem,h2):

    '''
    Determinates the resonant fields and intensities of the spectrum using the expression for the first order perturbation limit. The intensity is calculated as the product of the transition rate (probability of transition), the Boltzmann factor (Boltzmann distribution) and a frecuency to field conversion factor.
    
    Parameters
    ----------
    
    Blist : np.array
        Magnetic field values that are evaluated to find the resonant fields.
      
    Blist2 : np.array
        Magnetic field values that are interpolate to produce the spectrum.
    Elist : np.array
        List of the energies from the hamiltonian.
    Vlist : np.array
        List of the eigenvectors of the hamiltonian.
    dim : float
        Dimension of the total hamiltonian matrix.
    Freq : float
        Frequency of operation of the microwave radiation in GHz.
    isx : np.array
        Pauli matrix of the total spin (electronic, nuclear spin and angular momentum) contribution in the x direction.
    isy : np.array
        Pauli matrix of the total spin (electronic, nuclear spin and angular momentum) contribution in the y direction.
    isz : np.array
        Pauli matrix of the total spin (electronic, nuclear spin and angular momentum) contribution in the z direction.
    nx : np.array 
        Vectors (points in the grid) to consider in the calculation of the spectrum in the x direction.
    ny : np.array 
        Vectors (points in the grid) to consider in the calculation of the spectrum in the y direction.
    nz : np.array 
        Vectors (points in the grid) to consider in the calculation of the spectrum in the z direction.
    Tem : float
        Temperature of the system.
    h2 : np.array
        Zeeman interaction matrix of the system.
        
    Returns
    -------
    resfield : list
        List of the resonant fields of the system.
    intensy : list
        List of the intensity of the spectrum, evaluated in the resonant fields.
    '''
    none=np.zeros((0,dim,dim),dtype=np.complex128)
    resfield,intensy,_,_=Nresinaw(Blist,Blist2,Elist,Vlist,dim,Freq,isx,isy,isz,nx,ny,nz,Tem,h2,none,none)
    return resfield,intensy

def Omegaparal(args):
    '''
    Wrap function for the parallel calculation of the hamiltonian energies and eigenvectors as well as the resonant fields and intensities of the spectrum.
    
    Parameters
    ----------
    
    nx : np.array 
        Vectors (points in the grid) to consider in the calculation of the spectrum in the x direction.
    ny : np.array 
        Vectors (points in the grid) to consider in the calculation of the spectrum in the y direction.
    nz : np.array 
        Vectors (points in the grid) to consider in the calculation of the spectrum in the z direction.
    
    Blist1 : np.array
        Magnetic field values that are evaluated to find the resonant fields.
      
    Blist2 : np.array
        Magnetic field values that are interpolate to produce the spectrum.
    
    h1 : np.array
        Matrix of the hamiltonian including all not Zeeman interactions.
        
    hzex : np.array
        Matrix of the x axis Zeeman interaction.
        
    hzey : np.array
        Matrix of the y axis Zeeman interaction.
        
    hzez : np.array
        Matrix of the z axis Zeeman interaction.
        
    dim : float
        Dimension of the total hamiltonian matrix.
        
    Freq : float
        Frequency of operation of the microwave radiation in GHz.
    
    Tem : float
        Temperature of the system.
        
    isx : np.array
        Pauli matrix of the total spin (electronic, nuclear spin and angular momentum) contribution in the x direction.
        
    isy : np.array
        Pauli matrix of the total spin (electronic, nuclear spin and angular momentum) contribution in the y direction.
        
    isz : np.array
        Pauli matrix of the total spin (electronic, nuclear spin and angular momentum) contribution in the z direction.
    
    eta : float
        Percentage of the voigitan profile that corresponds to a gaussian profile, from 0 to 1.
    gst : np.array
        Derivatives of the hamiltonian of the strains that do not depend on the field, from Strainops.
    gze : np.array
        Derivatives of the hamiltonian of the strains proportional to the field, from Strainops.
    
    Returns
    -------
    
    resfield : np.array
        List of the resonant fields of the system.
    allesint : np.array
        List of the intensity of the spectrum, evaluated in the resonant fields.
    labels : np.array
        Identity of each resonance, from Nresinaw.
    widths : np.array
        Standard deviations in mT of the gaussian lines due to the strains.
    
    '''
    (nx,ny,nz,Blist1,Blist2,h1,hzex,hzey,hzez,dim,Freq,Temp,isx,isy,isz,eta,gst,gze)=args
    Elist1,Vlist1,h2=Padaptarray(Blist1,h1,hzex,hzey,hzez,nx,ny,nz)
    #Elist1,Vlist1=Pretrack(Elist1,Vlist1)
    splines=cubichers(Blist1,Elist1,axis=0)
    Elist2=splines(Blist2)
    gzn=nx*gze[:,0]+ny*gze[:,1]+nz*gze[:,2]
    resfield,intensy,labels,widths=Nresinaw(Blist2,Blist1,Elist2,Vlist1,dim,Freq,isx,isy,isz,nx,ny,nz,Temp,h2,gst,gzn)
    if len(resfield)>0:
        allesint=np.array(intensy,dtype=np.float64)
        resfield=np.array(resfield,dtype=np.float64)
        return resfield,allesint,np.array(labels,dtype=np.int64),np.array(widths,dtype=np.float64)
    else:
        return np.array([]),np.array([]),np.array([],dtype=np.int64),np.array([])


@njit
def Caltriangle(sketch,Bmin,dB,allres,allint,labels,hulk,weight):
    '''
    Creates a sketch spectrum using a barycentral mesh of triangles to calculate the contribution of the resonant fields and their intensities in the final spectrum. The result of this process is later convolute to generate the corrected EPR spectrum. 
    
    Parameters
    ----------
    
    sketch : np.array
        Array of zeros that will contain the resulting sketch.
    
    Bmin : float
        Minimun value of the magnetic field.
    
    dB : float
        Delta difference between the magnetic field values.
    
    allres: list
        List of the resonant fields of the system.
        
    allint : np.array
        List of the intensity of the spectrum, evaluated in the resonant fields.
        
    labels : np.array
        Identity of each resonant field, with the shape of allres and in increasing order in each row: pair of levels, number of resonances of the pair and position among them. The empty places have the maximum integer.
    
    hulk : np.array
        Smaller convex poligon tha contains all the points require for the simulation.
    
    weight : np.array
        Normalized value of the weight of the points to evaluate it's contribution to the spectrum.
        
    '''
    
    #Barycentral mesh of triangles
    numd=20  # Resolution
    tpoints=(numd*(numd+1))/2.0
    ncol=labels.shape[1]
    empty=np.iinfo(np.int64).max
    for tx in range(len(hulk)):
        i1=hulk[tx,0]
        i2=hulk[tx,1]
        i3=hulk[tx,2]
        pointweg=(weight[i1]+weight[i2]+weight[i3])/3.0/tpoints
        c2=0
        c3=0
        for c1 in range(ncol):
            lab=labels[i1,c1]
            if lab==empty:
                break
            #Same resonance in the three vertices. One that is lost in a vertex doesn't affect the others
            while c2<ncol-1 and labels[i2,c2]<lab:
                c2+=1
            while c3<ncol-1 and labels[i3,c3]<lab:
                c3+=1
            if labels[i2,c2]!=lab or labels[i3,c3]!=lab:
                continue
            B1,B2,B3=allres[i1,c1],allres[i2,c2],allres[i3,c3]
            I1,I2,I3=allint[i1,c1],allint[i2,c2],allint[i3,c3]
            for i in range(numd):
                for j in range(numd-i):
                    k=numd-1-i-j
                    w1=i/(numd-1)
                    w2=j/(numd-1)
                    w3=k/(numd-1)
                    Bin=w1*B1+w2*B2+w3*B3
                    Iint=w1*I1+w2*I2+w3*I3
                    xdam=(Bin-Bmin)/dB
                    igdam=int(np.floor(xdam))
                    frac=xdam-igdam
                    #If it is outside the range
                    if 0 <=igdam<len(sketch):
                        sketch[igdam]+=Iint*pointweg*(1.0-frac)
                    if 0<=igdam+1<len(sketch):
                        sketch[igdam+1]+=Iint*pointweg*frac

@njit
def Caltrianglew(sketch,widths,Bmin,dB,allres,allint,allwid,labels,hulk,weight):
    '''
    Same calculation of Caltriangle with a width for each resonance. The contribution of each point is shared between the two sketches with the nearest widths, in such a way that the variance of the line is exact.

    Parameters
    ----------
    
    sketch : np.array
        Array of zeros that will contain the sketches, one row for each value of widths.
    widths : np.array
        Standard deviations in mT that correspond to the rows of sketch, in increasing order and starting from zero.
    allwid : np.array
        Standard deviations in mT of the resonances of the system.
    Bmin,dB,allres,allint,labels,hulk,weight :
        See Caltriangle.
        
    '''
    numd=20  # Resolution
    tpoints=(numd*(numd+1))/2.0
    ncol=labels.shape[1]
    empty=np.iinfo(np.int64).max
    for tx in range(len(hulk)):
        i1=hulk[tx,0]
        i2=hulk[tx,1]
        i3=hulk[tx,2]
        pointweg=(weight[i1]+weight[i2]+weight[i3])/3.0/tpoints
        c2=0
        c3=0
        for c1 in range(ncol):
            lab=labels[i1,c1]
            if lab==empty:
                break
            #Same resonance in the three vertices. One that is lost in a vertex doesn't affect the others
            while c2<ncol-1 and labels[i2,c2]<lab:
                c2+=1
            while c3<ncol-1 and labels[i3,c3]<lab:
                c3+=1
            if labels[i2,c2]!=lab or labels[i3,c3]!=lab:
                continue
            B1,B2,B3=allres[i1,c1],allres[i2,c2],allres[i3,c3]
            I1,I2,I3=allint[i1,c1],allint[i2,c2],allint[i3,c3]
            W1,W2,W3=allwid[i1,c1],allwid[i2,c2],allwid[i3,c3]
            for i in range(numd):
                for j in range(numd-i):
                    k=numd-1-i-j
                    w1=i/(numd-1)
                    w2=j/(numd-1)
                    w3=k/(numd-1)
                    Bin=w1*B1+w2*B2+w3*B3
                    Iint=w1*I1+w2*I2+w3*I3
                    xdam=(Bin-Bmin)/dB
                    igdam=int(np.floor(xdam))
                    frac=xdam-igdam
                    #Shared between two widths
                    wid=w1*W1+w2*W2+w3*W3
                    row=min(max(np.searchsorted(widths,wid)-1,0),len(widths)-2)
                    up=(wid**2-widths[row]**2)/(widths[row+1]**2-widths[row]**2)
                    up=min(max(up,0.0),1.0)
                    #If it is outside the range
                    if 0<=igdam<sketch.shape[1]:
                        sketch[row,igdam]+=Iint*pointweg*(1.0-frac)*(1.0-up)
                        sketch[row+1,igdam]+=Iint*pointweg*(1.0-frac)*up
                    if 0<=igdam+1<sketch.shape[1]:
                        sketch[row,igdam+1]+=Iint*pointweg*frac*(1.0-up)
                        sketch[row+1,igdam+1]+=Iint*pointweg*frac*up

def Trianglespec(partresult,Exp,Hpp,hulk,weight):
    '''
    Adds the resonances of all the orientations over the triangles of the grid and gives them their line shape.
    
    Parameters
    ----------
    
    partresult : list
        Output of Omegaparal or Betaparal for each orientation: resonant fields, intensities, identity of the resonances and widths due to the strains.
    Exp : Class
        Container for the experimental conditions.
    Hpp : list
        Peak to peak distance in mT, for gaussian and lorentzian profiles.
    hulk : np.array
        Triangles of the grid.
    weight : np.array
        Weight of each orientation.
        
    Returns
    -------
    
    espec : np.array
        EPR spectrum.
    '''
    nodes=len(partresult)
    mtrans=0
    if nodes>0:
        mtrans=max([len(res[0]) for res in partresult])
    allres=np.zeros((nodes,mtrans),dtype=np.float64)
    allint=np.zeros((nodes,mtrans),dtype=np.float64)
    allwid=np.zeros((nodes,mtrans),dtype=np.float64)
    labels=np.full((nodes,mtrans),np.iinfo(np.int64).max,dtype=np.int64)
    for ide,(Bv,Iv,Lv,Wv) in enumerate(partresult):
        na=len(Bv)
        if na>0:
            allres[ide,:na]=Bv
            allint[ide,:na]=Iv
            labels[ide,:na]=Lv
            allwid[ide,:na]=Wv
    Bmin=Exp.Frange[0]
    dB=(Exp.Frange[1]-Exp.Frange[0])/(Exp.Points-1)
    if not np.any(allwid):
        sketch=np.zeros(Exp.Points)
        Caltriangle(sketch,Bmin,dB,allres,allint,labels,hulk,weight)
        #Convolution of the function to create the derivated spectrum
        return Voigtconv(sketch,dB,Hpp)
    #A line much wider than the field range is flat, so the widths are limited to three times the range
    allwid=np.minimum(allwid,3.0*(Exp.Frange[1]-Exp.Frange[0]))
    step=1.1
    first=0.25*dB
    rows=max(int(np.ceil(np.log(np.max(allwid)/first)/np.log(step))),0)+1
    widths=np.concatenate(([0.0],first*step**np.arange(rows)))
    sketch=np.zeros((len(widths),Exp.Points))
    Caltrianglew(sketch,widths,Bmin,dB,allres,allint,allwid,labels,hulk,weight)
    return Voigtconv(sketch,dB,Hpp,widths)

def Powder(Hamer,Expe,M=70,graph=True):  #Method ASG
    '''
    Wrap function for the simulation of the EPR spectrum for powder samples.
    
    Parameters
    ----------
    
    Hamer : Class
        Container for the hamiltonian parameters of the system.
    
    Expe : Class
        Container for the experimental conditions.
        
    M : int
        Number of divisions for the Delaunay grid.
        
    graph : Bool
        Plots the resulting spectrum.
    
    Returns
    -------
    
    Bfield : np.array
        Array of the magnetic field.
    Intensity : np.array
        Array of the counts of the spectrum.
    
    Example
    -------
    
    .. code-block:: python
    
       import matplotlib.pyplot as plt
       import epraya as epr
       import numpy as np
       Ham,Exp,_=epr.Start()
       Ham.S=3/2
       Ham.I=1
       Ham.g=np.array([2.003, 2, 2])
       Ham.A=np.array([200, 200, 200])  #Hyperfine constant
       Ham.D=np.array([800,200])      #Zero field D and E
       Ham.Hpp=[0, 10]
       Ham.Nucl='Cr'
       Exp.Freq=9.4
       Exp.Points=4096
       Exp.Temperature=300
       Exp.Frange=[0,800]
       B,spc=epr.Powder(Ham,Exp)
       
    .. image:: /_static/pow.PNG
       :alt: Plot of the Powder function
       :align: center
    '''
    iwas,jwas,kwas,weight,hulk=Delaunay(Expe,M,Hamer)
    Bfield,Intensity=Calpowder(Hamer,Expe,iwas,jwas,kwas,weight,hulk)
    if graph:
        if is_notebook():
            import plotly.graph_objects as pgo
            import plotly.colors as pc
            graphp=pgo.Figure(data=pgo.Scatter(x=Bfield,y=Intensity, mode='lines',name="Spectrum",line=dict(color='navy')))
            graphp.update_layout(
                title={'text':'EPR spectrum','xanchor':'center','yanchor':'auto','x':0.45, 'y':0.95,
                       'font': dict(family='Georgia', size=24,color='black')},
                xaxis=dict(title='Field [mT]',showline=True,linecolor='black',mirror=True,linewidth=2,showgrid=True,gridcolor='black',range=[Bfield[0],Bfield[-1]+2])
                ,yaxis=dict(title='Counts [A. U.]',showline=True,linecolor='black',mirror=True,linewidth=2,showgrid=True,gridcolor='black'),
                plot_bgcolor='white',
                width=1000,
                height=600,
                margin=dict(l=50,r=50,b=50,t=70,pad=4),
                showlegend=True)
            graphp.add_hline(y=0,line_color="black",line_width=1)
            graphp.add_vline(x=0,line_color="black",line_width=1)
            graphp.show()
        else:
            fig,ax=plt.subplots(figsize=(10,6))
            ax.plot(Bfield,Intensity,color='navy',label='Spectrum')
            formatter=EngFormatter(sep='')
            ax.yaxis.set_major_formatter(formatter)
            ax.set_xlabel('Magnetic field [mT]')
            ax.set_ylabel('Counts [A. U.]')
            ax.set_title('EPR Spectrum')
            ax.legend()
            ax.grid(True)
            plt.show()
        return Bfield,Intensity
    else:
        return Bfield,Intensity

def Calpowder(Hamer,Expe,iwas,jwas,kwas,weight,hulk):
    '''
    Function for the simulation of the EPR spectrum for powder samples.
    
    Parameters
    ----------
    
    Hamer : Class
        Container for the hamiltonian parameters of the system.
    
    Expe : Class
        Container for the experimental conditions.
        
    iwas : np.array
        Vectors (points in the grid) to consider in the calculation of the spectrum in the x direction.
    
    jwas : np.array
        Vectors (points in the grid) to consider in the calculation of the spectrum in the y direction.

        
    kwas : np.array
        Vectors (points in the grid) to consider in the calculation of the spectrum in the z direction.
        

    weight : np.array
        Normalized value of the weight of the points to evaluate it's contribution to the spectrum.
    
    hulk : array_like
        Smaller convex poligon tha contains all the points require for the simulation.
    
    Returns
    -------
    espac1 : np.array
        Array of the magnetic field.

    espectotal : np.array
        Array of the counts of the spectrum.
    
    Example
    -------
    
    >>> import matplotlib.pyplot as plt
    >>> import epraya as epr
    >>> import numpy as np
    >>> Ham,Exp,_=epr.Start()
    >>> Ham.S=3/2
    >>> Ham.I=1
    >>> Ham.g=np.array([2.003, 2, 2])
    >>> Ham.A=np.array([200, 200, 200])  #Hyperfine constant00
    >>> Ham.D=np.array([800,200])      #Zero field D and E
    >>> Ham.Hpp=[0, 10]
    >>> Ham.Nucl='Cr'
    >>> Exp.Freq=9.4
    >>> Exp.Points=4096
    >>> Exp.Temperature=300
    >>> Exp.Frange=[0,800]
    >>> iwas,jwas,kwas,wieght,hulk=epr.Delaunay(Exp)
    >>> print(epr.Calpowder(Ham,Exp,iwas,jwas,kwas,wieght,hulk))
    (array([0.00000000e+00, 1.95360195e-01, 3.90720391e-01, ...,
        7.99609280e+02, 7.99804640e+02, 8.00000000e+02], shape=(4096,)),
     array([ 2.53307523e-11,  2.78648892e-11,  3.02508002e-11, ...,
        -8.30092288e-21, -5.25160427e-21, -3.89635156e-21], shape=(4096,)))

    '''
    Ham=deepcopy(Hamer)
    Exp=deepcopy(Expe)
    #For powder samples using the method of the Delaunay triangles
    if Exp.Freq<=0:
        raise ValueError("Frequency can't be a negative or zero value")
    if Exp.Frange[0]<0:
        Exp.Frange[0]=0
        print("WARNING: A negative value has been used, changing it to zero.")
    if Exp.Frange[0]>=Exp.Frange[1]:
        raise ValueError("Field range can't be from higher to lower values.")
    Ham.D,Ham.A=np.asarray(Ham.D),np.asarray(Ham.A)
    Ham.Bk2,Ham.Bk4=np.asarray(Ham.Bk2),np.asarray(Ham.Bk4)
    Ham.Bk6,Ham.Q=np.asarray(Ham.Bk6),np.asarray(Ham.Q)
    Ham.A=Ham.A/1000
    Ham.D=Ham.D/1000
    Ham.Q=Ham.Q/1000
    Ham.Bk2=Ham.Bk2/1000
    Ham.Bk4=Ham.Bk4/1000
    Ham.Bk6=Ham.Bk6/1000
    Ham.Hpp[0],Ham.Hpp[1]=Ham.Hpp[0]/1.0,Ham.Hpp[1]/1.0
    if Ham.Hpp[0]==0.0 and Ham.Hpp[1]!=0.0:
        eta=1.0
    elif Ham.Hpp[0]!=0.0 and Ham.Hpp[1]==0.0:
        eta=0.0
    else:
        eta=Ham.eta
    dim=int(2*Ham.S+1)*int(2*Ham.I+1)*int(2*Ham.L+1)
    Ham=chaframe(Ham,Exp)
    sx,sy,sz=Pauli(Ham.S)
    ix,iy,iz=Pauli(Ham.I)
    isx=np.kron(sx,np.eye(int(2*Ham.I+1)))
    isx=np.kron(np.eye(int(2*Ham.L+1)),isx)
    isx=np.asarray(isx,dtype=np.complex128)
    isy=np.kron(sy,np.eye(int(2*Ham.I+1)))
    isy=np.kron(np.eye(int(2*Ham.L+1)),isy)
    isy=np.asarray(isy,dtype=np.complex128)
    isz=np.kron(sz,np.eye(int(2*Ham.I+1)))
    isz=np.kron(np.eye(int(2*Ham.L+1)),isz)
    isz=np.asarray(isz,dtype=np.complex128)
    #Transition rate value
    issx=Ham.g[0,0]*isx+Ham.g[0,1]*isy+Ham.g[0,2]*isz
    issy=Ham.g[1,0]*isx+Ham.g[1,1]*isy+Ham.g[1,2]*isz
    issz=Ham.g[2,0]*isx+Ham.g[2,1]*isy+Ham.g[2,2]*isz
    isx,isy,isz=issx,issy,issz
    E=Exp.Freq
    espac1=np.linspace(Exp.Frange[0],Exp.Frange[1],Exp.Points)
    beta=(scic.physical_constants["Bohr magneton"][0]/scic.physical_constants["Planck constant"][0])/1e12
    betan=(scic.physical_constants["nuclear magneton"][0]/scic.physical_constants["Planck constant"][0])/1e12
    h1=np.zeros((dim,dim),dtype='complex')
    hzex=np.asarray(beta*Hze(sx,sy,sz,Ham.g,[1,0,0],dim),dtype=complex)
    hzey=np.asarray(beta*Hze(sx,sy,sz,Ham.g,[0,1,0],dim),dtype=complex)
    hzez=np.asarray(beta*Hze(sx,sy,sz,Ham.g,[0,0,1],dim),dtype=complex)
    if Ham.S>=1:
        h1=h1+Stevensrot(sx,sy,sz,Ham.S,Ham,dim,Exp)
    if Ham.L!=0:
        h1=h1+Lorbit(sx,sy,sz,Ham.lc,dim,Ham.L)
    if Ham.I!=0:
        h1=h1+Hfi(sx,sy,sz,ix,iy,iz,Ham.A,dim)
        nhzex=np.asarray(betan*Nhze(Ham.I,ix,iy,iz,dim,Ham.Nucl,[1,0,0]),dtype=complex)
        nhzey=np.asarray(betan*Nhze(Ham.I,ix,iy,iz,dim,Ham.Nucl,[0,1,0]),dtype=complex)
        nhzez=np.asarray(betan*Nhze(Ham.I,ix,iy,iz,dim,Ham.Nucl,[0,0,1]),dtype=complex)
        hzex-=nhzex
        hzey-=nhzey
        hzez-=nhzez
    if np.any(Ham.Q):
        h1=h1+Qii(ix,iy,iz,Ham.Q,dim)

    h1=np.asarray(h1,dtype=complex)
    gst,gze=Strainops(Ham,Exp,dim)
    espectotal=np.zeros(Exp.Points)
    Blist1=np.linspace(Exp.Frange[0],Exp.Frange[1],500)
    Blist2=np.linspace(Exp.Frange[0],Exp.Frange[1],Exp.Points)
    ttdo=[]#Works to do in parallel
    for omega in range(0,len(weight)):
        if np.isclose(weight[omega],0):
            continue
        nx,ny,nz=iwas[omega],jwas[omega],kwas[omega]
        currenttdo=(nx,ny,nz,Blist1,Blist2,h1,hzex,hzey,hzez,dim,Exp.Freq,Exp.Temperature,isx,isy,isz,eta,gst,gze)
        ttdo.append(currenttdo)
    with threadpool_limits(limits=1,user_api='blas'):
        partresult=Parallel(n_jobs=-3,backend="loky")(delayed(Omegaparal)(t) for t in ttdo)
    #Calculate over the triangles
    espectotal=Trianglespec(partresult,Exp,Ham.Hpp,hulk,weight)
    return espac1,espectotal



def Mulpol(Hamer,Expe,M=70,graph=True):
    '''
    Function for the simulation of the EPR spectrum for powder samples of multiple interactive or non interactive systems (from 2 to 4 systems). If there is an interaction between the systems (electron-eletron or hiperfine), solves the total hamiltonian. Otherwise, use the function Calpowder and sums the contributions to the total spectrum.
    
    Parameters
    ----------
    
    Hamer : Class
        Container for the hamiltonian parameters of the systems.
    
    Expe : Class
        Container for the experimental conditions.

    M : int
        Number of divisions for the Delaunay grid.
        
    graph : Bool
        Plots the resulting spectrum.
    
    Returns
    -------
    
    fild1 : np.array
        Array of the magnetic field.

    sumespct : np.array
        Array of the counts of the spectrum.
    
    Example
    -------
    .. code-block:: python
    
       import matplotlib.pyplot as plt
       import epraya as epr
       import numpy as np
       Ham,Exp,_=epr.Start(2)
       Ham.S1=1
       Ham.S2=1
       Ham.I1=1/2
       Ham.I2=1/2
       Ham.g1=np.array([2.003, 2, 2])
       Ham.g2=np.array([3.003, 3, 3])
       Ham.A1=np.array([200, 200, 200])
       Ham.A2=np.array([100, 100, 100])
       Ham.Hpp1=[0, 10]
       Exp.Freq1=9.4
       Exp.Points1=4096
       Exp.Temperature1=300
       Exp.Frange1=[0,800]
       B,spc=epr.Mulpol(Ham,Exp)
       
    .. image:: /_static/mulpol.PNG
       :alt: Plot of the Mulpol function
       :align: center
    '''
    Ham=deepcopy(Hamer)
    iwas,jwas,kwas,weight,hulk=Delaunay(Expe,M,Hamer)
    numberes=len(Ham.Mulham)
    for inka in range(0,numberes):
        Expe.Mexp[inka].Freq=Expe.Mexp[0].Freq
        Expe.Mexp[inka].Points=Expe.Mexp[0].Points
        Expe.Mexp[inka].Temperature=Expe.Mexp[0].Temperature
        Expe.Mexp[inka].Fdirection=Expe.Mexp[0].Fdirection
        Expe.Mexp[inka].Frange=Expe.Mexp[0].Frange
    Exp=deepcopy(Expe)
    submixes=set()
    if hasattr(Ham,'Amix') and Ham.Amix:
        submixes.update(Ham.Amix.keys())
    if hasattr(Ham,'Xmix') and Ham.Xmix:
        submixes.update(Ham.Xmix.keys())
    relations={i: [] for i in range(numberes)}
    for (u,v) in submixes:
        relations[u].append(v)
        relations[v].append(u)
    numboint=[] #Number of systems that take place in the same process
    looked=set()
    for ipl in range(numberes):
        if ipl not in looked:
            aktuell=[]
            lastone=[ipl]
            while lastone:
                nowdat=lastone.pop(0)
                if nowdat not in looked:
                    looked.add(nowdat)
                    aktuell.append(nowdat)
                    lastone.extend(relations[nowdat])
            numboint.append(sorted(aktuell))
    sumespct=np.zeros(Exp.Mexp[0].Points)
    for elka in numboint:
        if len(elka)==1:
            Ham.Mulham[elka[0]].Hpp[0]=Ham.Mulham[0].Hpp[0]/1.0
            Ham.Mulham[elka[0]].Hpp[1]=Ham.Mulham[0].Hpp[1]/1.0
            Ham.Mulham[elka[0]].eta=Ham.Mulham[0].eta
            fild1,fild2=Calpowder(Ham.Mulham[elka[0]],Exp.Mexp[elka[0]],iwas,jwas,kwas,weight,hulk)
            sumespct+=fild2
        else:
            if Exp.Mexp[0].Freq<=0:
                raise ValueError("Frequency can't be a negative or zero value")
            if Exp.Mexp[0].Frange[0]<0:
                Exp.Mexp[0].Frange[0]=0
                print("WARNING: A negative value has been used, changing it to zero.")
            if Exp.Mexp[0].Frange[0]>=Exp.Mexp[0].Frange[1]:
                raise ValueError("Field range can't be from higher to lower values.")
            Ham.Mulham[0].Hpp[0],Ham.Mulham[0].Hpp[1]=Ham.Mulham[0].Hpp[0]/1.0,Ham.Mulham[0].Hpp[1]/1.0
            if Ham.Mulham[0].Hpp[0]==0.0 and Ham.Mulham[0].Hpp[1]!=0.0:
                Ham.Mulham[0].eta=1.0
            elif Ham.Mulham[0].Hpp[0]!=0.0 and Ham.Mulham[0].Hpp[1]==0.0:
                Ham.Mulham[0].eta=0.0
            else:
                Ham.Mulham[0].eta=Ham.Mulham[0].eta
            Pmatrixs={}
            Pmatrixi={}
            E=Exp.Mexp[0].Freq
            espac1=np.linspace(Exp.Mexp[0].Frange[0],Exp.Mexp[0].Frange[1],Exp.Mexp[0].Points)
            beta=(scic.physical_constants["Bohr magneton"][0]/scic.physical_constants["Planck constant"][0])/1e12
            betan=(scic.physical_constants["nuclear magneton"][0]/scic.physical_constants["Planck constant"][0])/1e12
            dim=1
            dimerq=[]
            for orko in elka:
                dim*=int(2*Ham.Mulham[orko].S+1)*int(2*Ham.Mulham[orko].I+1)
                dimerq.append(int(2*Ham.Mulham[orko].S+1)*int(2*Ham.Mulham[orko].I+1))
            h1=np.zeros((dim,dim),dtype='complex')
            hzex=0
            hzey=0
            hzez=0
            def Kroexpand(HZE,lnumbe,dims):
                if lnumbe==0:
                    firstep=HZE
                else:
                    firstep=np.eye(dims[0],dtype=complex)
                for i in range(1,len(dims)):
                    if i==lnumbe:
                        firstep=np.kron(firstep,HZE)
                    else:
                        firstep=np.kron(firstep,np.eye(dims[i],dtype=complex))
                return firstep
            for orka in elka:
                Ham.Mulham[orka].D,Ham.Mulham[orka].A=np.asarray(Ham.Mulham[orka].D),np.asarray(Ham.Mulham[orka].A)
                Ham.Mulham[orka].Q=np.asarray(Ham.Mulham[orka].Q)
                Ham.Mulham[orka].A=Ham.Mulham[orka].A/1000
                Ham.Mulham[orka].D=Ham.Mulham[orka].D/1000
                Ham.Mulham[orka].Q=Ham.Mulham[orka].Q/1000
                Ham.Mulham[orka].Bk2,Ham.Mulham[orka].Bk4=np.asarray(Ham.Mulham[orka].Bk2),np.asarray(Ham.Mulham[orka].Bk4)
                Ham.Mulham[orka].Bk6=np.asarray(Ham.Mulham[orka].Bk6)
                Ham.Mulham[orka].Bk2=Ham.Mulham[orka].Bk2/1000
                Ham.Mulham[orka].Bk4=Ham.Mulham[orka].Bk4/1000
                Ham.Mulham[orka].Bk6=Ham.Mulham[orka].Bk6/1000
                Ham.Mulham[orka]=chaframe(Ham.Mulham[orka],Exp.Mexp[orka])
                Pmatrixs[orka]=Pauli(Ham.Mulham[orka].S)
                Pmatrixi[orka]=Pauli(Ham.Mulham[orka].I)                
                hzexx=np.asarray(beta*Hze(Pmatrixs[orka][0],Pmatrixs[orka][1],Pmatrixs[orka][2],Ham.Mulham[orka].g,[1,0,0],dimerq[elka.index(orka)]),dtype=complex)
                hzex+=Kroexpand(hzexx,elka.index(orka),dimerq)
                hzeyy=np.asarray(beta*Hze(Pmatrixs[orka][0],Pmatrixs[orka][1],Pmatrixs[orka][2],Ham.Mulham[orka].g,[0,1,0],dimerq[elka.index(orka)]),dtype=complex)
                hzey+=Kroexpand(hzeyy,elka.index(orka),dimerq)
                hzezz=np.asarray(beta*Hze(Pmatrixs[orka][0],Pmatrixs[orka][1],Pmatrixs[orka][2],Ham.Mulham[orka].g,[0,0,1],dimerq[elka.index(orka)]),dtype=complex)
                hzez+=Kroexpand(hzezz,elka.index(orka),dimerq)
                if Ham.Mulham[orka].S>=1:
                    h1=h1+Kroexpand(Stevensrot(Pmatrixs[orka][0],Pmatrixs[orka][1],Pmatrixs[orka][2],Ham.Mulham[orka].S,Ham.Mulham[orka],dimerq[elka.index(orka)],Exp.Mexp[orka]),elka.index(orka),dimerq)
                if Ham.Mulham[orka].I!=0:
                    h1=h1+Kroexpand(Hfi(Pmatrixs[orka][0],Pmatrixs[orka][1],Pmatrixs[orka][2],Pmatrixi[orka][0],Pmatrixi[orka][1],Pmatrixi[orka][2],Ham.Mulham[orka].A,dimerq[elka.index(orka)]),elka.index(orka),dimerq)
                    nhzexx=np.asarray(betan*Nhze(Ham.Mulham[orka].I,Pmatrixi[orka][0],Pmatrixi[orka][1],Pmatrixi[orka][2],dimerq[elka.index(orka)],Ham.Mulham[orka].Nucl,[1,0,0]),dtype=complex)
                    nhzex=Kroexpand(nhzexx,elka.index(orka),dimerq)
                    nhzeyy=np.asarray(betan*Nhze(Ham.Mulham[orka].I,Pmatrixi[orka][0],Pmatrixi[orka][1],Pmatrixi[orka][2],dimerq[elka.index(orka)],Ham.Mulham[orka].Nucl,[0,1,0]),dtype=complex)
                    nhzey=Kroexpand(nhzeyy,elka.index(orka),dimerq)
                    nhzezz=np.asarray(betan*Nhze(Ham.Mulham[orka].I,Pmatrixi[orka][0],Pmatrixi[orka][1],Pmatrixi[orka][2],dimerq[elka.index(orka)],Ham.Mulham[orka].Nucl,[0,0,1]),dtype=complex)
                    nhzez=Kroexpand(nhzezz,elka.index(orka),dimerq)
                    hzex-=nhzex
                    hzey-=nhzey
                    hzez-=nhzez
                if np.any(Ham.Mulham[orka].Q):
                    h1=h1+Kroexpand(Qii(Pmatrixi[orka][0],Pmatrixi[orka][1],Pmatrixi[orka][2],Ham.Mulham[orka].Q,dimerq[elka.index(orka)]),elka.index(orka),dimerq)
            if isinstance(Ham,Multham):
               #Spin operators of system k embedded in the product space of the interacting systems
                def Sintothis(k,a):
                    return Kroexpand(np.kron(Pmatrixs[k][a],np.eye(int(2*Ham.Mulham[k].I+1))),elka.index(k),dimerq)
                def Iintothis(k,a):
                    return Kroexpand(np.kron(np.eye(int(2*Ham.Mulham[k].S+1)),Pmatrixi[k][a]),elka.index(k),dimerq)
                for ilar in elka:
                    for jlar in elka:
                        if ilar==jlar:
                            continue
                        Aref=Ham.Amix.get((ilar,jlar))
                        if Aref is not None and np.any(Aref):
                            Aref=np.asarray(Aref)/1000.0
                            Aref=Aref*np.eye(3)
                            h1+=sum(Aref[a,b]*(Sintothis(ilar,a)@Iintothis(jlar,b)) for a in range(3) for b in range(3))
                        Xref=Ham.Xmix.get((ilar,jlar))
                        if Xref is not None and np.any(Xref):
                            Xref=np.asarray(Xref)/1000.0
                            Xref=Xref*np.eye(3)
                            h1+=sum(Xref[a,b]*(Sintothis(ilar,a)@Sintothis(jlar,b)) for a in range(3) for b in range(3))
            h1=np.asarray(h1,dtype=complex)
            #Strains of each centre in the product space
            gst,gze=[],[]
            for pos,orka in enumerate(elka):
                gsk,gzk=Strainops(Ham.Mulham[orka],Exp.Mexp[orka],dimerq[pos])
                gst.extend(Kroexpand(op,pos,dimerq) for op in gsk)
                gze.extend([Kroexpand(op,pos,dimerq) for op in axes] for axes in gzk)
            gst=np.array(gst,dtype=complex).reshape(-1,dim,dim)
            gze=np.array(gze,dtype=complex).reshape(-1,3,dim,dim)
            #For the total magnetic moment of the system
            stodx=np.zeros((dim,dim),dtype='complex')
            stody=np.zeros((dim,dim),dtype='complex')
            stodz=np.zeros((dim,dim),dtype='complex')
            pla=0
            for pla in elka:
                if Ham.Mulham[pla].S>0:
                    #Transition rate with the zeeman interaction
                    gp,sp=Ham.Mulham[pla].g,Pmatrixs[pla]
                    sxe1,sye1,sze1=[gp[a,0]*sp[0]+gp[a,1]*sp[1]+gp[a,2]*sp[2] for a in range(3)]
                    sxe2=np.array([[1.0]])
                    sye2=np.array([[1.0]])
                    sze2=np.array([[1.0]])
                    for plo in elka:
                        dims=int(2*Ham.Mulham[plo].S+1)
                        dimi=int(2*Ham.Mulham[plo].I+1)
                        dimt=dims*dimi
                        if pla==plo:
                            sx3=np.kron(sxe1,np.eye(dimi))
                            sy3=np.kron(sye1,np.eye(dimi))
                            sz3=np.kron(sze1,np.eye(dimi))
                        else:
                            sx3=np.eye(dimt)
                            sy3=np.eye(dimt)
                            sz3=np.eye(dimt)
                        sxe2=np.kron(sxe2,sx3)
                        sye2=np.kron(sye2,sy3)
                        sze2=np.kron(sze2,sz3)
                    stodx+=sxe2
                    stody+=sye2
                    stodz+=sze2
            espectotal=np.zeros(Exp.Mexp[0].Points)
            Blist1=np.linspace(Exp.Mexp[0].Frange[0],Exp.Mexp[0].Frange[1],50)
            Blist2=np.linspace(Exp.Mexp[0].Frange[0],Exp.Mexp[0].Frange[1],Exp.Mexp[0].Points)
            ttdo=[]#Works to do in parallel
            for omega in range(0,len(weight)):
                if np.isclose(weight[omega],0):
                    continue
                nx,ny,nz=iwas[omega],jwas[omega],kwas[omega]
                currenttdo=(nx,ny,nz,Blist1,Blist2,h1,hzex,hzey,hzez,dim,Exp.Mexp[0].Freq,Exp.Mexp[0].Temperature,stodx,stody,stodz,Ham.Mulham[0].eta,gst,gze)
                ttdo.append(currenttdo)
            with threadpool_limits(limits=1,user_api='blas'):
                partresult=Parallel(n_jobs=-3,backend="loky")(delayed(Betaparal)(t) for t in ttdo)
            #Calculate over the triangles
            espectotal=Trianglespec(partresult,Exp.Mexp[0],Ham.Mulham[0].Hpp,hulk,weight)
            sumespct+=espectotal
            fild1=espac1
    if graph:
        if is_notebook():
            import plotly.graph_objects as pgo
            import plotly.colors as pc
            graphp=pgo.Figure(data=pgo.Scatter(x=fild1,y=sumespct,mode='lines',name="Spectrum",line=dict(color='navy')))
            graphp.update_layout(
                title={'text':'EPR spectrum','xanchor':'center','yanchor':'auto','x':0.45, 'y':0.95,
                       'font': dict(family='Georgia', size=24,color='black')},
                xaxis=dict(title='Field [mT]',showline=True,linecolor='black',mirror=True,linewidth=2,showgrid=True,gridcolor='black',range=[fild1[0],fild1[-1]+10])
                ,yaxis=dict(title='Counts [A. U.]',showline=True,linecolor='black',mirror=True,linewidth=2,showgrid=True,gridcolor='black'),
                plot_bgcolor='white',
                width=1000,
                height=600,
                margin=dict(l=50,r=50,b=50,t=70,pad=4),
                showlegend=True)
            graphp.add_hline(y=0,line_color="black",line_width=1)
            graphp.add_vline(x=0,line_color="black",line_width=1)
            graphp.show()
        else:
            fig,ax=plt.subplots(figsize=(10,6))
            ax.plot(fild1,sumespct,color='navy',label='Spectrum')
            formatter=EngFormatter(sep='')
            ax.yaxis.set_major_formatter(formatter)
            ax.set_xlabel('Magnetic field [mT]')
            ax.set_ylabel('Counts [A. U.]')
            ax.set_title('EPR Spectrum')
            ax.legend()
            ax.grid(True)
            plt.show()
    return fild1,sumespct

def Betaparal(args):
    '''
    Wrap function for the parallel calculation of the hamiltonian energies and eigenvectors as well as the resonant fields and intensities of the spectrum for multisystems.
    
    Parameters
    ----------
    
    nx : np.array 
        Vectors (points in the grid) to consider in the calculation of the spectrum in the x direction.
    ny : np.array 

        Vectors (points in the grid) to consider in the calculation of the spectrum in the y direction.
    nz : np.array 
        Vectors (points in the grid) to consider in the calculation of the spectrum in the z direction.
    
    Blist1 : np.array
        Magnetic field values that are evaluated to find the resonant fields.
      
    Blist2 : np.array
        Magnetic field values that are interpolate to produce the spectrum.
    
    h1 : np.array
        Matrix of the hamiltonian including all not Zeeman interactions.
        
    hzex : np.array
        Matrix of the x axis Zeeman interaction.
        
    hzey : np.array
        Matrix of the y axis Zeeman interaction.

    hzez : np.array
        Matrix of the z axis Zeeman interaction.
        
    dim : float
        Dimension of the total hamiltonian matrix.
        
    Freq : float
        Frequency of operation of the microwave radiation in GHz.
    
    Tem : float
        Temperature of the system.
        
    isx : np.array
        Pauli matrix of the total spin (electronic, nuclear spin and angular momentum) contribution in the x direction.

    isy : np.array
        Pauli matrix of the total spin (electronic, nuclear spin and angular momentum) contribution in the y direction.
        
    isz : np.array
        Pauli matrix of the total spin (electronic, nuclear spin and angular momentum) contribution in the z direction.
    
    eta : float
        Percentage of the voigitan profile that corresponds to a gaussian profile, from 0 to 1.
    gst : np.array
        Derivatives of the hamiltonian of the strains that do not depend on the field, from Strainops.
    gze : np.array
        Derivatives of the hamiltonian of the strains proportional to the field, from Strainops.
    
    Returns
    -------
    
    resfield : np.array
        List of the resonant fields of the system.
    allesint : np.array
        List of the intensity of the spectrum, evaluated in the resonant fields.
    labels : np.array
        Identity of each resonance, from Nresinaw.
    widths : np.array
        Standard deviations in mT of the gaussian lines due to the strains.
    
    '''
    (nx,ny,nz,Blist1,Blist2,h1,hzex,hzey,hzez,dim,Freq,Temp,isx,isy,isz,eta,gst,gze)=args
    nBlist=Blist1[:,np.newaxis,np.newaxis]
    h4=nx*hzex+ny*hzey+nz*hzez
    hzet=h4[np.newaxis,:,:]
    h3=h1[np.newaxis,:,:]+nBlist*hzet
    Elist1,Vlist1=np.linalg.eigh(h3)
    splines=cubichers(Blist1,Elist1,axis=0)
    Elist2=splines(Blist2)
    gzn=nx*gze[:,0]+ny*gze[:,1]+nz*gze[:,2]
    resfield,intensy,labels,widths=Nresinaw(Blist2,Blist1,Elist2,Vlist1,dim,Freq,isx,isy,isz,nx,ny,nz,Temp,h4,gst,gzn)
    if len(resfield)>0:
        allesint=np.array(intensy,dtype=np.float64)
        resfield=np.array(resfield,dtype=np.float64)
        return resfield,allesint,np.array(labels,dtype=np.int64),np.array(widths,dtype=np.float64)
    else:
        return np.array([]),np.array([]),np.array([],dtype=np.int64),np.array([])
