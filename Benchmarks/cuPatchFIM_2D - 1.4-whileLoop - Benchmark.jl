#vierte Optimierung cuPatchFIM_2D.jl und aufbauend auf cuPatchFIM_2D - 1.3-Chunk.jl

include("../2D solver/gridMod2D.jl")
include("../2D solver/triangleMod2D.jl")
# using PlotlyJS, CSV
# # using CairoMakie
# # using Makie
# using Ferrite,CUDA, Test
# using ForwardDiff
# using Roots
# using RootSolvers
# #using Plots
# using FerriteGmsh
# using BenchmarkTools
# using IntervalArithmetic, IntervalRootFinding
# #using BenchmarkPlots, StatsPlots
# using DataFrames
# using .Triangle_Mod
# using .Grid2D_Mod



using Ferrite,CUDA, Test
using ForwardDiff
using Roots
using RootSolvers
using Plots
using FerriteGmsh
using BenchmarkTools
using IntervalArithmetic, IntervalRootFinding
using BenchmarkPlots, StatsPlots
using DataFrames
using .Triangle_Mod
using .Grid2D_Mod

#random function
function fi(x) 
    y = rand(1:10) * 0.001
    x + rand(0.001:y:0.03)
end

# connect obtuse Angle with neighbouring triangles' node 
function fixObtuseAngle2D(oT,grid, top)
    for (i,j) in oT
        patch = getcells(top.cell_neighbor[i])
        for p in patch 
            x = filter(xi->xi!=j, getcells(grid)[i].nodes)
            if((x[1] in getcells(grid)[p].nodes) && (x[2] in getcells(grid)[p].nodes))
                #connect with node and if still obtuse repeat with this triangle and two new nodes 
                y1 = filter(yi->yi!=x[1] && yi!=x[2], getcells(grid)[p].nodes)
                push!(getcells(grid),Triangle((y1[1],j,x[1])))
                push!(getcells(grid),Triangle((y1[1],j,x[2])))
            end 
        end
    end 
end  

#Dictionary wird anhand der Seedvertices mit 1000ern initalisiert 
function gpu_initialization!(v,b,d)
    tid = (threadIdx().x-1) + (blockIdx().x-1) * blockDim().x 
    stride = blockDim().x*gridDim().x
    ix = 1
   
    
    # if((tid + 1) in b)
    #     Φᵥ = 0
    # else
    #     Φᵥ = 1000
    # end
    @inbounds d[b[tid + 1]] = 0.0f0 
   
    
    return nothing
end

#Active_PatchList wird initalisiert anhand der Seedvertices
function createActive_PatchList(seedVertices,colors,colorsM,grid,sizeOnePartion)
    activeList_PatchM = reshape([],0,sizeOnePartion)
    for k in 1:(size(getcells(grid))[1])
        for i in 1:(size(seedVertices)[1])
            if(seedVertices[i] in Triangle_(k,grid).nodes)
                for c in 1:(size(colors)[1])
                    if(k in colorsM[[c],:])
                        activeList_PatchM = [activeList_PatchM; colorsM[[c],:]] 
                    end
                end
            end
        end
    end
    return unique(activeList_PatchM, dims = 1)
end

function createActive_PatchList_indices(seedVertices,colors,colorsM,grid,sizeOnePartion)
    activeList_PatchM = reshape([],0,1)
    for k in 1:(size(getcells(grid))[1])
        for i in 1:(size(seedVertices)[1])
            if(seedVertices[i] in Triangle_(k,grid).nodes)
                for c in 1:(size(colors)[1])
                    if(k in colorsM[[c],:])
                        activeList_PatchM = [activeList_PatchM; c] 
                    end
                end
            end
        end
    end
    return unique(activeList_PatchM, dims = 1)
end

#Parallelized GEO 
function parallel_initializeGEO(f,d_GEO,d_cells, d_nodesA, amountOfCells)
    tid = (threadIdx().x - 1) + (blockIdx().x - 1) * blockDim().x
    bid = blockIdx().x
    totalThreads = blockDim().x * gridDim().x
    tid1 = 

    if (tid + 1 > amountOfCells)
        #@cuprintln("thread $tid, block $bid, totalThreads $totalThreads")
        return nothing 
    end
    d_GEO[(tid*4)+1,1] = abs(calculateEdgeLength(d_nodesA[d_cells[tid+1].nodes[1]],d_nodesA[d_cells[tid+1].nodes[2]])[1])
    d_GEO[(tid*4)+1,2] = abs(calculateEdgeLength(d_nodesA[d_cells[tid+1].nodes[1]],d_nodesA[d_cells[tid+1].nodes[2]])[2])
    d_GEO[(tid*4)+2,1] = abs(calculateEdgeLength(d_nodesA[d_cells[tid+1].nodes[2]],d_nodesA[d_cells[tid+1].nodes[3]])[1])
    d_GEO[(tid*4)+2,2] = abs(calculateEdgeLength(d_nodesA[d_cells[tid+1].nodes[2]],d_nodesA[d_cells[tid+1].nodes[3]])[2])
    d_GEO[(tid*4)+3,1] = abs(calculateEdgeLength(d_nodesA[d_cells[tid+1].nodes[3]],d_nodesA[d_cells[tid+1].nodes[1]])[1])
    d_GEO[(tid*4)+3,2] = abs(calculateEdgeLength(d_nodesA[d_cells[tid+1].nodes[3]],d_nodesA[d_cells[tid+1].nodes[1]])[2])
    d_GEO[(tid*4)+4,1] = f
    d_GEO[(tid*4)+4,2] = 0.0
    
    return nothing 
end

function parallel_initializeVAL(d_dictionary,amountOfCells, d_cells, d_VAL_Array)
    tid = (threadIdx().x - 1) + (blockIdx().x - 1) * blockDim().x
    bid = blockIdx().x
    totalThreads = blockDim().x * gridDim().x
    
    if (tid + 1 > amountOfCells)
        #@cuprintln("thread $tid, block $bid, totalThreads $totalThreads")
        return nothing 
    end

    
    d_VAL_Array[(tid*3) + 1] = d_dictionary[d_cells[tid + 1].nodes[1]]
    d_VAL_Array[(tid*3) + 2] = d_dictionary[d_cells[tid + 1].nodes[2]]
    d_VAL_Array[(tid*3) + 3] = d_dictionary[d_cells[tid + 1].nodes[3]]
    
    return nothing 
end

#NBH alternative Version, die optimierung erklären, vorher war esj anders 
function initializeNBH(grid, top)
    a = Array{Int,1}()
    
    for i in 1:size(getcells(grid))[1]
        for j in getcells(grid)[i].nodes
            push!(a,j)
        end 
    end  

    #von allen Vertices, die Betrag der Indices wie oft diese im Grid vorkommt 
    soiV = Array{Int,1}()
    for i in a
        push!(soiV,size(top.vertex_to_cell[i])[1])
    end

    #Das Array zusammen addiert ergibt eine Summe 
    sumOfsoiV = sum(soiV)
    NBH = zeros(Int64, sumOfsoiV)
    h = 0 
    for i in a
        for j in top.vertex_to_cell[i]
            h += 1
            for k in 1:3
                if(getcells(grid,j).nodes[k] == i)
                    NBH[h] = ((j-1) * 3) + k
                end
            end             
        end 
    end
    #v1 = 1; v2 = 2,4,7; v4= 3,... usw. 
    return NBH, soiV 
        
end

#soiVSum: alle Schritte aufsummiert von soiV bis zum aktiven Triangle für NBH  
function caluculateSoiVSum(soiV,grid)
    s = size(getcells(grid))[1]
    a = zeros(Int64,s)
    
    q = 0
    j = 0
    q_help = 0
    for i in 2:s
        q = sum(soiV[1+j*3:((i-1)*3)])
        q_help += q 
        a[i] = q_help 
        j += 1
    end 
   
    return a
end
#parallelized caluculateSoiVSum
function parallel_caluculateSoiVSum(d_soiV,d_soiVSum_Array, amountOfCells) #reduction 
    tid = (threadIdx().x - 1) + (blockIdx().x - 1) * blockDim().x
    bid = blockIdx().x
    totalThreads = blockDim().x * gridDim().x
    tid1 = tid + 2 
    if (tid1 > amountOfCells)
        #@cuprintln("thread $tid, block $bid, totalThreads $totalThreads")
        return nothing 
    end
    q = 0
    for i in 1:((tid1-1)*3)
        q += d_soiV[i]
    end 
    d_soiVSum_Array[tid1] = q  
   
    return nothing
end
#Hilfsfunction zur Berechnung der Traveltime 
gh(lambda,x1,x2,y1,y2,phi_k,phi_j,f) = (lambda*abs(phi_k-phi_j))+phi_k+(f*(sqrt((x1-lambda*x2)^2 + (y1-lambda*y2)^2)))

#local solver for structured 2d triangle mesh  
function localSolver2D_1(g11,g12,g21,g22,g31,g32,f,i,valValue1,valValue2,idx,VALout,VALin,rComp)
    if (valValue1 < valValue2)
        #node1 ist der Node mit der kürzeren Zeit als node2, dies ist wichtig um die Gleichung aus dem Paper zu erfüllen
        phi_k = valValue1
        phi_j = valValue2
        
        x_1 = g11
        x_2 = g21
        y_1 = g12
        y_2 = g22
        t = phi_k - phi_j
        if ((f^2 * x_1^2 * y_2^4 * abs(t)^2 - 2 * f^2 *  x_1 * x_2 * y_1 * y_2^3 * abs(t)^2 + f^2 * x_2^4 * y_1^2 * abs(t)^2 + f^2 * x_1^2 * x_2^2 * y_2^2 * abs(t)^2 + f^2 * x_2^2 * y_1^2 * y_2^2 * abs(t)^2 - 2 * f^2 * x_1 * x_2^3 * y_1 * y_2 * abs(t)^2 - x_2^2 * y_1^2 * abs(t)^4 - x_1^2 * y_2^2 * abs(t)^4 + 2 * x_1 * x_2 * y_1 * y_2 * abs(t)^4) < 0.0)
            r1 = -1.0
            r2 = -1.0 
        else
            r1 = (-sqrt(f^2 * x_1^2 * y_2^4 * abs(t)^2 - 2 * f^2 *  x_1 * x_2 * y_1 * y_2^3 * abs(t)^2 + f^2 * x_2^4 * y_1^2 * abs(t)^2 + f^2 * x_1^2 * x_2^2 * y_2^2 * abs(t)^2 + f^2 * x_2^2 * y_1^2 * y_2^2 * abs(t)^2 - 2 * f^2 * x_1 * x_2^3 * y_1 * y_2 * abs(t)^2 - x_2^2 * y_1^2 * abs(t)^4 - x_1^2 * y_2^2 * abs(t)^4 + 2 * x_1 * x_2 * y_1 * y_2 * abs(t)^4) - x_1 * x_2 * abs(t)^2 - y_1 * y_2 * abs(t)^2 + f^2 * x_2^2 * y_1 * y_2 + f^2 * x_1 * x_2 * y_2^2 + f^2 * x_1 * x_2^3 + f^2 *  y_1 * y_2^3)/(-x_2^2 * abs(t)^2 - y_2^2 * abs(t)^2 + 2 * f^2 * x_2^2 * y_2^2 + f^2 * x_2^4 + f^2 * y_2^4)
            r2 = (sqrt(f^2 * x_1^2 * y_2^4 * abs(t)^2 - 2 * f^2 *  x_1 * x_2 * y_1 * y_2^3 * abs(t)^2 + f^2 * x_2^4 * y_1^2 * abs(t)^2 + f^2 * x_1^2 * x_2^2 * y_2^2 * abs(t)^2 + f^2 * x_2^2 * y_1^2 * y_2^2 * abs(t)^2 - 2 * f^2 * x_1 * x_2^3 * y_1 * y_2 * abs(t)^2 - x_2^2 * y_1^2 * abs(t)^4 - x_1^2 * y_2^2 * abs(t)^4 + 2 * x_1 * x_2 * y_1 * y_2 * abs(t)^4) - x_1 * x_2 * abs(t)^2 - y_1 * y_2 * abs(t)^2 + f^2 * x_2^2 * y_1 * y_2 + f^2 * x_1 * x_2 * y_2^2 + f^2 * x_1 * x_2^3 + f^2 *  y_1 * y_2^3)/(-x_2^2 * abs(t)^2 - y_2^2 * abs(t)^2 + 2 * f^2 * x_2^2 * y_2^2 + f^2 * x_2^4 + f^2 * y_2^4)
        end
        re1 = gh(r1,g11,g21,g12,g22,phi_k,phi_j,f)
        re2 = gh(r2,g11,g21,g12,g22,phi_k,phi_j,f)
        

        #p = abs(phi_k-phi_j) + (f*(((g11*g21) + (g12*g22))/((g21)^2 + (g22)^2)))
        #result = gh(p,g11,g21,g12,g22,phi_k,phi_j,f)
    else
        #hier falls der andere Node eine kürzere Zeit hatte 
        phi_k = valValue2
        phi_j = valValue1
        # c1 = g31,g32
        # c2 = g21,g22
        if phi_k >= 1000.0
            if VALin[idx] == 0.0
                VALout[idx] -= 1000.0
            end
            return nothing
        end

        x_1 = g31
        x_2 = g21
        y_1 = g32
        y_2 = g22
        t = phi_k - phi_j
        if ((f^2 * x_1^2 * y_2^4 * abs(t)^2 - 2 * f^2 *  x_1 * x_2 * y_1 * y_2^3 * abs(t)^2 + f^2 * x_2^4 * y_1^2 * abs(t)^2 + f^2 * x_1^2 * x_2^2 * y_2^2 * abs(t)^2 + f^2 * x_2^2 * y_1^2 * y_2^2 * abs(t)^2 - 2 * f^2 * x_1 * x_2^3 * y_1 * y_2 * abs(t)^2 - x_2^2 * y_1^2 * abs(t)^4 - x_1^2 * y_2^2 * abs(t)^4 + 2 * x_1 * x_2 * y_1 * y_2 * abs(t)^4) < 0.0)
            r1 = -1.0
            r2 = -1.0 
        else
            r1 = (-sqrt(f^2 * x_1^2 * y_2^4 * abs(t)^2 - 2 * f^2 *  x_1 * x_2 * y_1 * y_2^3 * abs(t)^2 + f^2 * x_2^4 * y_1^2 * abs(t)^2 + f^2 * x_1^2 * x_2^2 * y_2^2 * abs(t)^2 + f^2 * x_2^2 * y_1^2 * y_2^2 * abs(t)^2 - 2 * f^2 * x_1 * x_2^3 * y_1 * y_2 * abs(t)^2 - x_2^2 * y_1^2 * abs(t)^4 - x_1^2 * y_2^2 * abs(t)^4 + 2 * x_1 * x_2 * y_1 * y_2 * abs(t)^4) - x_1 * x_2 * abs(t)^2 - y_1 * y_2 * abs(t)^2 + f^2 * x_2^2 * y_1 * y_2 + f^2 * x_1 * x_2 * y_2^2 + f^2 * x_1 * x_2^3 + f^2 *  y_1 * y_2^3)/(-x_2^2 * abs(t)^2 - y_2^2 * abs(t)^2 + 2 * f^2 * x_2^2 * y_2^2 + f^2 * x_2^4 + f^2 * y_2^4)
            r2 = (sqrt(f^2 * x_1^2 * y_2^4 * abs(t)^2 - 2 * f^2 *  x_1 * x_2 * y_1 * y_2^3 * abs(t)^2 + f^2 * x_2^4 * y_1^2 * abs(t)^2 + f^2 * x_1^2 * x_2^2 * y_2^2 * abs(t)^2 + f^2 * x_2^2 * y_1^2 * y_2^2 * abs(t)^2 - 2 * f^2 * x_1 * x_2^3 * y_1 * y_2 * abs(t)^2 - x_2^2 * y_1^2 * abs(t)^4 - x_1^2 * y_2^2 * abs(t)^4 + 2 * x_1 * x_2 * y_1 * y_2 * abs(t)^4) - x_1 * x_2 * abs(t)^2 - y_1 * y_2 * abs(t)^2 + f^2 * x_2^2 * y_1 * y_2 + f^2 * x_1 * x_2 * y_2^2 + f^2 * x_1 * x_2^3 + f^2 *  y_1 * y_2^3)/(-x_2^2 * abs(t)^2 - y_2^2 * abs(t)^2 + 2 * f^2 * x_2^2 * y_2^2 + f^2 * x_2^4 + f^2 * y_2^4)
        end
        re1 = gh(r1,g31,g21,g32,g22,phi_k,phi_j,f)
        re2 = gh(r2,g31,g21,g32,g22,phi_k,phi_j,f)

    end
    #Fallunterscheidung ob erechneter Wert kleiner ist als der vorherige, sonst verändert sich nichts 
    # if VALout[idx] == 1000.0
    #     VALout[idx] -= 1000.0
    # end
    rComp[idx,3] = gh(0,x_1,x_2,y_1,y_2,phi_k,phi_j,f)
    rComp[idx,4] = gh(1,x_1,x_2,y_1,y_2,phi_k,phi_j,f)
    #eventuell ein Array programmieren zum vergleichen der Werte 
    if r1 > 0.0 && r1 < 1.0
        rComp[idx,1] = re1
    elseif r2 > 0.0 && r2 < 1.0
        rComp[idx,2] = re2
    end
    
    # #hier den Vergleich ändern, verkürzen 
    if (rComp[idx,1] < rComp[idx,2])
        result = rComp[idx,1]
        p = r1
    else
        result = rComp[idx,2]
        p = r2 
    end
    if (rComp[idx,3] < rComp[idx,4])
        result1 = rComp[idx,3]
    else
        result1 = rComp[idx,4]
    end 
    if (result < result1)
        result2 = result
    else
        result2 = result1 
    end 
    #result = CUDA.findmin(rComp[1,:])[1]
    #if p > 0.0 && p < 1.0
    if VALin[idx] > result2
        VALout[idx] = result2
    else
        VALout[idx] = VALin[idx] 
    end
       
    
   
    return nothing
end

#local solver wird dreimal aufgerufen für alle drei Knoten im Dreieck 
function LocalSolverTriangle_1(g11,g12,g21,g22,g31,g32,f,i,valValue1,valValue2,tid,active_patchArray,VALout,VALin,rComp)
    #erster vertex aus dem getcells(grid) als i 
    idx = active_patchArray[tid + 1]*3-2
    localSolver2D_1(g11,g12,g21,g22,g31,g32,f,i,valValue1,valValue2,idx,VALout,VALin,rComp)
    #zweiter vertex aus dem getcells(grid) als i 
    idx = active_patchArray[tid + 1]*3-2+1
    localSolver2D_1(g11,g12,g31,g32,g21,g22,f,valValue1,i,valValue2,idx,VALout,VALin,rComp)
    #dritter vertex aus dem getcells(grid) als i
    idx = active_patchArray[tid + 1]*3-2+2
    localSolver2D_1(g31,g32,g11,g12,g21,g22,f,valValue2,i,valValue1,idx,VALout,VALin,rComp)
    return nothing
end

function MainUpdate(VALin,VALout,GEO,N,threadsPerBlock,active_patchArray,NBH,cellCount,Cv,amountOfTriangleinOnePatch,c,VALinCopy,soiV,soiVSum,rComp)
    # Initialise some variables.
    tid = (threadIdx().x - 1) + (blockIdx().x - 1) * blockDim().x
    bid = blockIdx().x
    totalThreads = blockDim().x * gridDim().x
    #thread = threadIdx().x - 1 
    # if(tid >= length(active_patchArray))
    #     #@cuprintln("thread $tid, block $bid, totalThreads $totalThreads")
    #     return nothing 
    # end
    if ((tid%(c*threadsPerBlock)) >= amountOfTriangleinOnePatch)
        #@cuprintln("thread $tid, block $bid, totalThreads $totalThreads")
        return nothing 
    end
    tid = (tid%(c*threadsPerBlock)) + (amountOfTriangleinOnePatch * floor(Int,((bid-1)/c)))
    #@cuprintln("thread $tid, block $bid, totalThreads $totalThreads")
    if (active_patchArray[tid+1] == 0)
        for i in 0:2
            Cv[floor(Int,(bid-1)/c)+1, (tid%amountOfTriangleinOnePatch)*3+1+i] = 1.0 
        end
        return nothing 
    else
        #Iterate 
        while tid < N
            g11 = GEO[active_patchArray[tid+1]*4-3,1]
            g12 = GEO[active_patchArray[tid+1]*4-3,2]
            g21 = GEO[active_patchArray[tid+1]*4-3+1,1]
            g22 = GEO[active_patchArray[tid+1]*4-3+1,2]
            g31 = GEO[active_patchArray[tid+1]*4-3+2,1]
            g32 = GEO[active_patchArray[tid+1]*4-3+2,2]
            f = GEO[active_patchArray[tid+1]*4-3+3,1]
            v1 = VALin[active_patchArray[tid + 1]*3-2]
            #d_VALin[d_active_patchArray_includes_Neighbour[7]*3-2+1]
            v2 = VALin[active_patchArray[tid + 1]*3-2+1]
            v3 = VALin[active_patchArray[tid + 1]*3-2+2]
            LocalSolverTriangle_1(g11,g12,g21,g22,g31,g32,f,v1,v2,v3,tid,active_patchArray,VALout,VALin,rComp)   
            sync_threads()
            #reconcile-stage in t 
            #steht für die verschieden vettices im Dreieck 
            a = soiVSum[active_patchArray[tid+1]]
            for j in 1:3
                idxx = (NBH[a+1]) #bei reconcile immer verändert den lese schritt 
                temp = VALout[idxx]
                for i in 1:soiV[(((active_patchArray[tid+1])-1)*3)+j]
                    #hier wird sich immer ein Vertex angeschaut von dem triangle 
                    idx = (NBH[a+i])
                    if(idx != 0)
                        hVar = VALout[idx]
                        if(hVar < temp)
                            temp = hVar
                        end
                    end
                end
                #für dieses Dreiecksvertex wird der Wert verändert in dem aktuellen Dreieck wo man sich befindet mit dem thread 
                #VALout[active_patchArray[tid + 1]*3-2+(j-1)] = 0.0
                #@cuprintln("thread $(tid + 1 - totalThreads), block $bid, temp $temp")
                VALout[active_patchArray[tid + 1]*3-2+(j-1)] = temp 

                a += soiV[(((active_patchArray[tid+1])-1)*3)+j]
                
            end
            tid += totalThreads
        end
        #sync_threads()
        #nochmal aufschreiben wie wir nbh realisieren wollen 
        #sync_threads()
        #@cuprintln("thread $index, block $stride")
        #man kann es ja so machen, dass man die werte von valin und valout vergleicht 
        #wenn Wert kleiner oder größer schreibt man 1 oder 0 in Cv-Array 
        #und die redcution ist dann einfach über alles iteriert und wenn alle 1 dann 1 wenn mindestens eins 0 dann 0 für C-Array
        #oder man macht wie im paper jeder thread hat immer zwei boolean values aus dem 1d-Array und macht eine AND operation darauf und dann werden threads halbiert 
        #und immer so weiter bis ein thread übrig bleibt
        return nothing
    end
end

function MainUpdate2(VALin,VALout,GEO,N,threadsPerBlock,active_patchArray,NBH,cellCount,Cv,amountOfTriangleinOnePatch,c,VALinCopy,soiV,soiVSum)
    # Initialise some variables.
    tid = (threadIdx().x - 1) + (blockIdx().x - 1) * blockDim().x
    bid = blockIdx().x
    totalThreads = blockDim().x * gridDim().x
    #thread = threadIdx().x - 1 
    if ((tid%(c*threadsPerBlock)) >= amountOfTriangleinOnePatch)
        #@cuprintln("thread $tid, block $bid, totalThreads $totalThreads")
        return nothing 
    end
    tid = (tid%(c*threadsPerBlock)) + (amountOfTriangleinOnePatch * floor(Int,((bid-1)/c)))
    if active_patchArray[tid+1] == 0
        #@cuprintln("thread $tid, block $bid, totalThreads $totalThreads")
        return nothing 
    else
        for i in 0:2
            #update Cv(p)
            #|| ((VALin[active_patchArray[tid + 1]*3-2+i] != VALout[active_patchArray[tid + 1]*3-2+i]) && (VALout[active_patchArray[tid + 1]*3-2+i] != 1000.0))
            if ((VALout[active_patchArray[tid + 1]*3-2+i] > 0.0) && (VALout[active_patchArray[tid + 1]*3-2+i] < 1000.0)) || VALin[active_patchArray[tid + 1]*3-2+i] == 0.0 
                
                #swap Valin and VALout
                #VALin[active_patchArray[tid + 1 - totalThreads]*3-2+i] = 0.0
                VALinCopy[active_patchArray[tid + 1]*3-2+i] = VALout[active_patchArray[tid + 1]*3-2+i]
                if (VALin[active_patchArray[tid + 1]*3-2+i] == VALinCopy[active_patchArray[tid + 1]*3-2+i])
                    Cv[floor(Int,(bid-1)/c)+1, (((tid)%amountOfTriangleinOnePatch)*3)+1+i] = 1.0
                end
                #@cuprintln("thread $(tid + 1 - totalThreads), block $bid, VALin $(VALin[active_patchArray[tid + 1 - totalThreads]*3-2+i])")
                VALout[active_patchArray[tid + 1]*3-2+i] = VALout[active_patchArray[tid + 1]*3-2+i] - VALout[active_patchArray[tid + 1]*3-2+i]
            end
        end
        sync_threads()
        return nothing 
    end
    
    
end

function MainUpdate3(VALin,VALout,GEO,N,threadsPerBlock,active_patchArray,NBH,cellCount,Cv,amountOfTriangleinOnePatch,c,VALinCopy,soiV,soiVSum)
    tid2 = (threadIdx().x - 1) + (blockIdx().x - 1) * blockDim().x
    bid = blockIdx().x
    totalThreads = blockDim().x * gridDim().x
    #thread = threadIdx().x - 1 
    if ((tid2%(c*threadsPerBlock)) >= amountOfTriangleinOnePatch)
        #@cuprintln("thread $tid, block $bid, totalThreads $totalThreads")
        return nothing 
    end
    tid2 = (tid2%(c*threadsPerBlock)) + (amountOfTriangleinOnePatch * floor(Int,((bid-1)/c)))
    if active_patchArray[tid2+1] == 0
        #@cuprintln("thread $tid, block $bid, totalThreads $totalThreads")
        return nothing 
    else
        
        while tid2 < N #hier kann die while-schleife eliminiert werden !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
            #reconcile-stage in p  
            a = soiVSum[active_patchArray[tid2+1]]
            for j in 1:3
                idxx = NBH[a+1] 
                
                temp = VALinCopy[idxx]
                for i in 1:soiV[(((active_patchArray[tid2+1])-1)*3)+j]
                    #hier wird sich immer ein Vertex angeschaut von dem triangle 
                    idx = NBH[a+i]
                    if(idx != 0)
                        hVar = VALinCopy[idx]
                        if(hVar < temp)
                            temp = hVar
                        end
                    end
                end
                #für dieses Dreiecksvertex wird der Wert verändert in dem aktuellen Dreieck wo man sich befindet mit dem thread 
                for i in 1:soiV[(((active_patchArray[tid2+1])-1)*3)+j]
                    #hier wird sich immer ein Vertex angeschaut von dem triangle 
                    idx = NBH[a+i]
                    if(idx != 0)
                        VALinCopy[idx] = temp 
                        #@cuprintln("thread $(tid2 + 1), block $bid, temp $( VALin[idx])")
                        #@cuprintln("index $idx, re $(VALout[idx])")
                    end
                end
                a += soiV[(((active_patchArray[tid2+1])-1)*3)+j]
            end
            tid2 += totalThreads
        end
        #sync_threads()

        return nothing 
    end
end

#einen Stream auf einen Wert reduzieren 
function reduce_grid_atomic(op, a, b,c,r)
    elements = blockDim().x*2
    thread = threadIdx().x
    block = blockIdx().x
    offset = ((block-1)%c) * elements
    
    # parallel reduction of values in a block
    d = 1
    while d < elements
        sync_threads()
        index = 2 * d * (thread-1) + 1
        @inbounds if index <= elements && offset+index+d <= r
            #@cuprintln "thread $thread: a[$(floor(Int,(block-1)/c)+1),$(offset+index)] + a[$(floor(Int,(block-1)/c)+1),$(offset+index+d)] = $(a[floor(Int,(block-1)/c)+1,offset+index]) + $(a[floor(Int,(block-1)/c)+1,offset+index+d]) = $(op(a[floor(Int,(block-1)/c)+1,offset+index], a[floor(Int,(block-1)/c)+1,offset+index+d]))"
            a[floor(Int,(block-1)/c)+1,offset+index] = op(a[floor(Int,(block-1)/c)+1,offset+index], a[floor(Int,(block-1)/c)+1,offset+index+d])
        end
        d *= 2
    end
    
    # atomic reduction of this block's value
    if thread == 1
        #@cuprintln "thread $thread: a[$(floor(Int,(block-1)/c)+1),$(offset + 1)] = $(a[floor(Int,(block-1)/c)+1,offset + 1])"
        # if a[floor(Int,(block-1)/c)+1,1] == 1
        #     b[floor(Int,(block-1)/c)+1] = 1
        # end
        @atomic b[floor(Int,(block-1)/c)+1] = op(b[floor(Int,(block-1)/c)+1], a[floor(Int,(block-1)/c)+1,offset + 1])
    end
    
    return
end


#size of patcharray muss wahrscheinlich angepasst werden, weil adjacent neighbour dynamisch gepusht werden 
function remove!(a, item, all_patches)
    #a, item, all_patches = vec(reshape((permutedims(PatchOneRing)),length(PatchOneRing),1)),1, all_patches
    h = findall(x->x==item, a)
    c = h 
    for i in 1:(size(all_patches[1,:])[1]-1)
        c = vcat(c, h.+i)
    end
    for i in sort(c)
        a[i] = 0
    end        
    #delete!(a,h+1)
    return a
end



function addNeighbourPatches_indices(C,amountOfNeighbourPatchesinOnePatch,d_active_patchList_indices,neighbourPatches_indices,d_ModifiedPatchOneRingArray,additionalBlocks, threadsPerBlock_addNeighbourPatches_indices)
    # Initialise some variables.
    tid = threadIdx().x
    tid1 = (threadIdx().x - 1) + (blockIdx().x - 1) * blockDim().x

    bid = blockIdx().x
    bid1 = floor(Int,(bid-1)/additionalBlocks)+1
    totalThreads = blockDim().x * gridDim().x
    if ((tid1+1) > amountOfNeighbourPatchesinOnePatch + ((bid1-1)*additionalBlocks*threadsPerBlock_addNeighbourPatches_indices))
        return nothing 
    end
    if d_active_patchList_indices[bid1,1] == 0
        return nothing 
    end 
    while tid1 < totalThreads 
        if (C[bid1] == 1)
            neighbourPatches_indices[((bid1-1)*amountOfNeighbourPatchesinOnePatch)+1+(tid1%(threadsPerBlock_addNeighbourPatches_indices*additionalBlocks))] = d_ModifiedPatchOneRingArray[((d_active_patchList_indices[bid1,1]-1) * amountOfNeighbourPatchesinOnePatch)+1+(tid1%(threadsPerBlock_addNeighbourPatches_indices*additionalBlocks))]
            # if neighbourPatches_indices[((bid1-1)*amountOfNeighbourPatchesinOnePatch)+tid] != 0
            #     amountOfAddedNeighbours[tid1+1] += 1  
            # end 
            #d_active_patchArray_includes_Neighbour[(sizeActivePatchList*amountOfTriangleinOnePatch + bid*amountOfTriangleinOnePatch)+tid] = d_all_patches[d_ModifiedPatchOneRingArray[(d_active_patchList_indices[bid]-1) * amountOfNeighbourPatchesinOnePatch],tid]
        end 
        tid1 += totalThreads
    end 
    return nothing 
end
function addNeighbourToActivePatchArray(active_patchArray_includes_Neighbour,all_patches,neighbourPatches_indices,sizeActivePatchList,amountOfTriangleinOnePatch,neighbourPatches_indices_indices,additionalBlocks,threadsPerBlock_addNeighbourToActivePatchArray)
    #tid = threadIdx().x
    bid = blockIdx().x
    tid1 = (threadIdx().x - 1) + (blockIdx().x - 1) * blockDim().x
    bid1 = floor(Int,(bid-1)/additionalBlocks)+1
    totalThreads = blockDim().x * gridDim().x
    if (tid1+1 > (amountOfTriangleinOnePatch + ((bid1-1)*additionalBlocks*threadsPerBlock_addNeighbourToActivePatchArray)))
        return nothing 
    end
    while tid1 < totalThreads 
        i = neighbourPatches_indices_indices[bid1]
        active_patchArray_includes_Neighbour[1+(tid1%(threadsPerBlock_addNeighbourToActivePatchArray*additionalBlocks))+((bid1-1)*amountOfTriangleinOnePatch)+(amountOfTriangleinOnePatch*sizeActivePatchList)] = all_patches[neighbourPatches_indices[i], (tid1%(threadsPerBlock_addNeighbourToActivePatchArray*additionalBlocks))+1]
        
        tid1 += totalThreads
    end 
    return nothing
end

#reduce_grid nochmal überprüfen 
function CheckNeighbour(VALin,GEO,NBH,Cv,C,cellCount,amountOfTriangleinOnePatch,all_patches,PatchOneRing,sizeAllPatches,amountOfNeighbourPatchesinOnePatch,active_patchArray,sizeActivePatchList,active_patchArray_includes_Neighbour,VALinCopy,soiV,soiVSum,d_rComp,d_ModifiedPatchOneRingArray, CvH, threadsPerBlock, blocksPerGrid_reduce,d_active_patchList_indices)
    #VALin,GEO,NBH,Cv,C,cellCount,amountOfTriangleinOnePatch,all_patches,PatchOneRing,sizeAllPatches,amountOfNeighbourPatchesinOnePatch,active_patchArray,sizeActivePatchList,active_patchArray_includes_Neighbour,VALinCopy,soiV,soiVSum,d_rComp,d_ModifiedPatchOneRingArray, CvH, threadsPerBlock, blocksPerGrid_reduce,d_active_patchList_indices = d_VALin,d_GEO,d_NBH,d_Cv,d_C,cellCount,amountOfTriangleinOnePatch,d_all_patches,PatchOneRing,sizeAllPatches,amountOfNeighbourPatchesinOnePatch,d_active_patchArray,sizeActivePatchList,d_active_patchArray_includes_Neighbour,d_VALinCopy, d_soiV,d_soiVSum,d_rComp, d_ModifiedPatchOneRingArray,CvH,threadsPerBlock_Check,blocksPerGrid_Check, d_active_patchList_indices   
    
    d_neighbourPatches_indices = CUDA.fill(0,sizeActivePatchList*amountOfNeighbourPatchesinOnePatch)

    @cuda threads=threadsPerBlock blocks=blocksPerGrid_reduce reduce_grid_atomic(&,CvH,C,Int(blocksPerGrid_reduce/size(C)[1]),amountOfTriangleinOnePatch*3)
    synchronize()
    
    #add this part is like add neigbour to active_List
    if (amountOfNeighbourPatchesinOnePatch > 256 &&  ((floor(Int,(amountOfNeighbourPatchesinOnePatch/256))+1) * size(C)[1]) < 1024)
        threadsPerBlock_addNeighbourPatches_indices = 256
        blocksPerGrid_addNeighbourPatches_indices = (floor(Int,(amountOfNeighbourPatchesinOnePatch/256))+1) * size(C)[1] 

    elseif  (floor(Int,(amountOfNeighbourPatchesinOnePatch/256))+1 * size(C)[1]) > 1024
        threadsPerBlock_addNeighbourPatches_indices = 512
        blocksPerGrid_addNeighbourPatches_indices = (floor(Int,(amountOfNeighbourPatchesinOnePatch/512))+1) * size(C)[1]  
    else
        threadsPerBlock_addNeighbourPatches_indices = amountOfNeighbourPatchesinOnePatch    
        blocksPerGrid_addNeighbourPatches_indices = size(C)[1]
    end 
    #add neigbour to L
    @cuda blocks = blocksPerGrid_addNeighbourPatches_indices threads=threadsPerBlock_addNeighbourPatches_indices addNeighbourPatches_indices(C,amountOfNeighbourPatchesinOnePatch,d_active_patchList_indices,d_neighbourPatches_indices,d_ModifiedPatchOneRingArray,Int(blocksPerGrid_addNeighbourPatches_indices/size(C)[1]), threadsPerBlock_addNeighbourPatches_indices)
    synchronize()
   
    neighbourPatches_indices_Check = unique!(d_neighbourPatches_indices)
    neighbourPatches_indices_indices = findall(x->x!=0,neighbourPatches_indices_Check)
    lengthOfNeighbourPatches_indices_indices = length(neighbourPatches_indices_indices)
    lengthOfNewActivePatchList = size(C)[1] + lengthOfNeighbourPatches_indices_indices 
    
    if (lengthOfNeighbourPatches_indices_indices != 0)
        if (amountOfTriangleinOnePatch > 256 &&  (floor(Int,(amountOfTriangleinOnePatch/256))+1 * size(C)[1]) < 1024)
            threadsPerBlock_addNeighbourToActivePatchArray = 256
            blocksPerGrid_addNeighbourToActivePatchArray = (floor(Int,(amountOfTriangleinOnePatch/256))+1) * lengthOfNeighbourPatches_indices_indices 
    
        elseif  (floor(Int,(amountOfTriangleinOnePatch/256))+1 * size(C)[1]) > 1024
            threadsPerBlock_addNeighbourToActivePatchArray = 512
            blocksPerGrid_addNeighbourToActivePatchArray = (floor(Int,(amountOfTriangleinOnePatch/512))+1) * lengthOfNeighbourPatches_indices_indices  
        else
            threadsPerBlock_addNeighbourToActivePatchArray = amountOfTriangleinOnePatch    
            blocksPerGrid_addNeighbourToActivePatchArray = lengthOfNeighbourPatches_indices_indices
        end 
        #Fehler hier irgendwo 
        @cuda threads=threadsPerBlock_addNeighbourToActivePatchArray blocks=blocksPerGrid_addNeighbourToActivePatchArray addNeighbourToActivePatchArray(active_patchArray_includes_Neighbour,all_patches,neighbourPatches_indices_Check,sizeActivePatchList,amountOfTriangleinOnePatch,neighbourPatches_indices_indices,Int(blocksPerGrid_addNeighbourToActivePatchArray/lengthOfNeighbourPatches_indices_indices), threadsPerBlock_addNeighbourToActivePatchArray)
        synchronize()

        
    end
    #print("2.1")
    #display(neighbourPatches_indices_Check)
    d_active_patchList_indices = CUDA.fill(0,lengthOfNewActivePatchList,1)

    if (sizeAllPatches > 256 && (Int(floor(sizeAllPatches/256)+1)) < 1024)
        threadsPerBlock_update = 256
        blocksPerGrid_update =  Int(floor(sizeAllPatches/256)+1)

    elseif (Int(floor(sizeAllPatches/256)+1)) > 1024
        threadsPerBlock_update = 512
        blocksPerGrid_update =  Int(floor(sizeAllPatches/512)+1)
    else
        threadsPerBlock_update = sizeAllPatches 
        blocksPerGrid_update = 1
    end
    

    for i in 1:lengthOfNewActivePatchList
        @cuda blocks = blocksPerGrid_update threads = threadsPerBlock_update  UpdateActive_PatchList_indices(d_active_patchList_indices, active_patchArray_includes_Neighbour, d_all_patches, amountOfTriangleinOnePatch, sizeAllPatches, i)
        synchronize()
    end 

    if (amountOfNeighbourPatchesinOnePatch > 256 && ((Int(floor(size(PatchOneRing[1,:])[1]/256)+1) * size(PatchOneRing)[1]) < 1024))
        threadsPerBlock_modify = 256
        blocksPerGrid_modify =  Int(floor(size(PatchOneRing[1,:])[1]/256)+1) * size(PatchOneRing)[1]

    elseif (Int(floor(size(PatchOneRing[1,:])[1]/256)+1) * size(PatchOneRing)[1]) > 1024
        threadsPerBlock_modify = 512
        blocksPerGrid_modify =  Int(floor(size(PatchOneRing[1,:])[1]/512)+1) * size(PatchOneRing)[1]
    else
        threadsPerBlock_modify = size(PatchOneRing[1,:])[1]   
        blocksPerGrid_modify = size(PatchOneRing)[1]
    end 
    @cuda blocks = blocksPerGrid_modify threads = threadsPerBlock_modify modify_PatchOneRing(d_ModifiedPatchOneRingArray, d_active_patchList_indices, size(d_active_patchList_indices)[1], lengthPatchOneRing, d_all_patches)
    synchronize()
    
    
    ############################################################

    #re-initzialize 
    VALout = CUDA.fill(1000.0f0, size(VALin)[1])
    Cv1 = zeros(Int,sizeActivePatchList,amountOfTriangleinOnePatch*3)
    copyto!(Cv1,Cv)
    global d_Cv = cu(vcat(Cv1,zeros(Int,lengthOfNeighbourPatches_indices_indices,amountOfTriangleinOnePatch*3)))
        
    #C1 = zeros(Int,sizeActivePatchList)
    #copyto!(C1,C)
    #global d_C = cu(vcat(C1,zeros(Int,amountOfAddedNeighbours[1])))
    global d_C = CUDA.fill(1,sizeActivePatchList+lengthOfNeighbourPatches_indices_indices)
    if ((size(all_patches[1,:])[1] > 256) && ((ceil(Int,amountOfTriangleinOnePatch/threadsPerBlock) * sizeActivePatchList + (ceil(Int,amountOfTriangleinOnePatch/threadsPerBlock)*lengthOfNeighbourPatches_indices_indices)) < 1024))
        threadsPerBlock = 256
        blocksPerGrid = ceil(Int,amountOfTriangleinOnePatch/threadsPerBlock) * sizeActivePatchList + (ceil(Int,amountOfTriangleinOnePatch/threadsPerBlock)*lengthOfNeighbourPatches_indices_indices) 
    
    elseif (ceil(Int,amountOfTriangleinOnePatch/threadsPerBlock) * sizeActivePatchList + (ceil(Int,amountOfTriangleinOnePatch/threadsPerBlock)*lengthOfNeighbourPatches_indices_indices)) > 1024
        threadsPerBlock = 512
        blocksPerGrid = ceil(Int,amountOfTriangleinOnePatch/threadsPerBlock) * sizeActivePatchList + (ceil(Int,amountOfTriangleinOnePatch/threadsPerBlock)*lengthOfNeighbourPatches_indices_indices) 
    
    else
        threadsPerBlock = size(all_patches[1,:])[1]
        blocksPerGrid = Int64(size(active_patchArray)[1]/threadsPerBlock) + lengthOfNeighbourPatches_indices_indices    
    end 
    N = threadsPerBlock * blocksPerGrid
    #do MainUpdate again with including neighbour patches 
    # @cuda blocks = blocksPerGrid threads = threadsPerBlock MainUpdate(VALin,VALout,GEO,N,threadsPerBlock,active_patchArray_includes_Neighbour,NBH,cellCount,d_Cv,amountOfTriangleinOnePatch,Int(blocksPerGrid/size(d_Cv)[1]),VALinCopy)
    # synchronize()
    @cuda blocks = blocksPerGrid threads = threadsPerBlock MainUpdate(VALin,VALout,GEO,N,threadsPerBlock,active_patchArray_includes_Neighbour,NBH,cellCount,d_Cv,amountOfTriangleinOnePatch,Int(blocksPerGrid/(sizeActivePatchList+lengthOfNeighbourPatches_indices_indices)),VALinCopy,soiV,soiVSum,d_rComp)
    synchronize()

    @cuda blocks = blocksPerGrid threads = threadsPerBlock MainUpdate2(VALin,VALout,GEO,N,threadsPerBlock,active_patchArray_includes_Neighbour,NBH,cellCount,d_Cv,amountOfTriangleinOnePatch,Int(blocksPerGrid/(sizeActivePatchList+lengthOfNeighbourPatches_indices_indices)),VALinCopy,soiV,soiVSum)
    synchronize()

    @cuda blocks = blocksPerGrid threads = threadsPerBlock MainUpdate3(VALin,VALout,GEO,N,threadsPerBlock,active_patchArray_includes_Neighbour,NBH,cellCount,d_Cv,amountOfTriangleinOnePatch,Int(blocksPerGrid/(sizeActivePatchList+lengthOfNeighbourPatches_indices_indices)),VALinCopy,soiV,soiVSum)
    synchronize()
    copyto!(VALin,VALinCopy)
    #Reduction 
    #@cuda threads=cld(length(d_Cv[1,:]),2) blocks=blocksPerGrid reduce_block(&,d_Cv,d_C, amountOfTriangleinOnePatch*3)
    if (size(all_patches[1,:])[1] > 256 && ((ceil(Int,(cld(length(d_Cv[1,:]),2))/256) * size(d_Cv)[1]) < 1024))
        threadsPerBlock = 256
        blocksPerGrid = ceil(Int,(cld(length(d_Cv[1,:]),2))/256) * size(d_Cv)[1]

    elseif ((ceil(Int,(cld(length(d_Cv[1,:]),2))/256) * size(d_Cv)[1]) > 1024)
        threadsPerBlock = 512
        blocksPerGrid = ceil(Int,(cld(length(d_Cv[1,:]),2))/512) * size(d_Cv)[1]
    else
        blocksPerGrid = size(d_C)[1]
        threadsPerBlock = cld(length(d_Cv[1,:]),2)    
    end 
    C2 = zeros(Int,size(d_Cv)[1],amountOfTriangleinOnePatch*3)
    copyto!(C2,d_Cv)
    #@cuda threads=threadsPerBlock blocks=blocksPerGrid reduce_grid_atomic(&,d_Cv,d_C,amountOfTriangleinOnePatch*3)
    @cuda threads=threadsPerBlock blocks=blocksPerGrid reduce_grid_atomic(&,cu(C2),d_C,Int(blocksPerGrid/size(C2)[1]),amountOfTriangleinOnePatch*3)
    synchronize()
   
    return d_C, d_Cv, d_active_patchList_indices, d_ModifiedPatchOneRingArray, active_patchArray_includes_Neighbour
end

function UpdateActive_PatchArray(NonConvergence_Indices,d_active_patchArray, d_active_patchArray_includes_Neighbour, amountOfTriangleinOnePatch)
    # Initialise some variables.
    tid = (threadIdx().x - 1) + (blockIdx().x - 1) * blockDim().x
    bid = blockIdx().x
    totalThreads = blockDim().x * gridDim().x
    
    if (tid + 1 > size(d_active_patchArray)[1])
        return nothing 
    end
    while tid < totalThreads
        idx = floor(Int, tid/amountOfTriangleinOnePatch)+1  
        #@cuprintln "idx $idx"
        d_active_patchArray[tid+1] = d_active_patchArray_includes_Neighbour[((NonConvergence_Indices[idx]-1)*amountOfTriangleinOnePatch)+(tid%amountOfTriangleinOnePatch)+1] 
        #@cuprintln "activePatchArray $(d_active_patchArray[(tid+1)])" 
        tid += totalThreads
    end
     
    return nothing
end



#UpdateActiveList
function UpdateActiveList(d_all_patches,C,Cv,amountOfTriangleinOnePatch,sizeActivePatchList, d_ModifiedPatchOneRingArray, active_patchArray_includes_Neighbour, sizeAllPatches, amountOfNeighbourPatchesinOnePatch,d_active_patchList_indices)
    #amountOfAddedNeighbours = CUDA.fill(0,size(C)[1]*amountOfNeighbourPatchesinOnePatch)
    d_neighbourPatches_indices = CUDA.fill(0,size(C)[1]*amountOfNeighbourPatchesinOnePatch)
    if (amountOfNeighbourPatchesinOnePatch > 256 &&  ((floor(Int,(amountOfNeighbourPatchesinOnePatch/256))+1) * size(C)[1]) < 1024)
        threadsPerBlock_addNeighbourPatches_indices = 256
        blocksPerGrid_addNeighbourPatches_indices = (floor(Int,(amountOfNeighbourPatchesinOnePatch/256))+1) * size(C)[1] 

    elseif  ((floor(Int,(amountOfNeighbourPatchesinOnePatch/256))+1) * size(C)[1]) > 1024
        threadsPerBlock_addNeighbourPatches_indices = 512
        blocksPerGrid_addNeighbourPatches_indices = (floor(Int,(amountOfNeighbourPatchesinOnePatch/512))+1) * size(C)[1]  
    else
        threadsPerBlock_addNeighbourPatches_indices = amountOfNeighbourPatchesinOnePatch    
        blocksPerGrid_addNeighbourPatches_indices = size(C)[1]
    end 
    #add neigbour to L
    @cuda blocks = blocksPerGrid_addNeighbourPatches_indices threads=threadsPerBlock_addNeighbourPatches_indices addNeighbourPatches_indices(C,amountOfNeighbourPatchesinOnePatch,d_active_patchList_indices,d_neighbourPatches_indices,d_ModifiedPatchOneRingArray,Int(blocksPerGrid_addNeighbourPatches_indices/size(C)[1]), threadsPerBlock_addNeighbourPatches_indices)
    synchronize()
 
    d_neighbourPatches_indices_Update = unique!(d_neighbourPatches_indices)
    neighbourPatches_indices_indices = findall(x->x!=0,d_neighbourPatches_indices_Update)
    lengthOfNeighbourPatches_indices_indices = length(neighbourPatches_indices_indices)

    
    if (lengthOfNeighbourPatches_indices_indices != 0)
        if (amountOfTriangleinOnePatch > 256 &&  ((floor(Int,(amountOfTriangleinOnePatch/256))+1) * size(C)[1]) < 1024)
            threadsPerBlock_addNeighbourToActivePatchArray = 256
            blocksPerGrid_addNeighbourToActivePatchArray = (floor(Int,(amountOfTriangleinOnePatch/256))+1) * lengthOfNeighbourPatches_indices_indices 
    
        elseif  (floor(Int,(amountOfTriangleinOnePatch/256))+1 * size(C)[1]) > 1024
            threadsPerBlock_addNeighbourToActivePatchArray = 512
            blocksPerGrid_addNeighbourToActivePatchArray = (floor(Int,(amountOfTriangleinOnePatch/512))+1) * lengthOfNeighbourPatches_indices_indices  
        else
            threadsPerBlock_addNeighbourToActivePatchArray = amountOfTriangleinOnePatch    
            blocksPerGrid_addNeighbourToActivePatchArray = lengthOfNeighbourPatches_indices_indices
        end 
        @cuda threads=threadsPerBlock_addNeighbourToActivePatchArray blocks=blocksPerGrid_addNeighbourToActivePatchArray addNeighbourToActivePatchArray(active_patchArray_includes_Neighbour,d_all_patches,d_neighbourPatches_indices_Update,sizeActivePatchList,amountOfTriangleinOnePatch,neighbourPatches_indices_indices,Int(blocksPerGrid_addNeighbourToActivePatchArray/lengthOfNeighbourPatches_indices_indices),threadsPerBlock_addNeighbourToActivePatchArray)
        synchronize()
    end
    
    C1 = cu(vcat(C,zeros(Int,lengthOfNeighbourPatches_indices_indices)))
    # Cv = cu(vcat(Cv,zeros(Int,amountOfAddedNeighbours[1],amountOfTriangleinOnePatch*3)))
    # Cv1 = Array{Int64,1}() 
    NonConvergence_Indices = findall(x->x==0,C1)
    d_NonConvergence_Indices = cu(NonConvergence_Indices)
    sizeNonConvergence_Indices = length(NonConvergence_Indices)
    if (sizeNonConvergence_Indices == 0)
        return 0
    end
    d_active_patchArray = CUDA.fill(0,(amountOfTriangleinOnePatch*(sizeNonConvergence_Indices)))

    if (amountOfTriangleinOnePatch > 256 && (Int(floor(amountOfTriangleinOnePatch/256)+1) * sizeNonConvergence_Indices) < 1024)
        threadsPerBlock_update = 256
        blocksPerGrid_update =  Int(floor(amountOfTriangleinOnePatch/256)+1) * sizeNonConvergence_Indices

    elseif (Int(floor(amountOfTriangleinOnePatch/256)+1) * sizeNonConvergence_Indices) > 1024
        threadsPerBlock_update = 512
        blocksPerGrid_update =  Int(floor(amountOfTriangleinOnePatch/512)+1) * sizeNonConvergence_Indices
    else
        threadsPerBlock_update = amountOfTriangleinOnePatch 
        blocksPerGrid_update = sizeNonConvergence_Indices
    end 
    
   
    @cuda blocks = blocksPerGrid_update threads = threadsPerBlock_update UpdateActive_PatchArray(d_NonConvergence_Indices, d_active_patchArray, active_patchArray_includes_Neighbour, amountOfTriangleinOnePatch)
    synchronize()
   
  
    
    if (sizeAllPatches > 256 && (Int(floor(sizeAllPatches/256)+1)) < 1024)
        threadsPerBlock_update = 256
        blocksPerGrid_update =  Int(floor(sizeAllPatches/256)+1)

    elseif (Int(floor(sizeAllPatches/256)+1)) > 1024
        threadsPerBlock_update = 512
        blocksPerGrid_update =  Int(floor(sizeAllPatches/512)+1)
    else
        threadsPerBlock_update = sizeAllPatches 
        blocksPerGrid_update = 1
    end
    d_active_patchList_indices = CUDA.fill(0,sizeNonConvergence_Indices,1)

    for i in 1:sizeNonConvergence_Indices
        @cuda blocks = blocksPerGrid_update threads = threadsPerBlock_update  UpdateActive_PatchList_indices(d_active_patchList_indices, d_active_patchArray, d_all_patches, amountOfTriangleinOnePatch, sizeAllPatches, i)
        synchronize()
    end 
    #print("3.")
    #display(d_active_patchList_indices)

    return d_active_patchArray, d_active_patchList_indices
end

#modify PatchOneRing, that all triangles from active PatchList are removed, that there are not doubled data in active_patchArray_includes_Neighbour
function modify_PatchOneRing(d_ModifiedPatchOneRingArray, d_active_patchList_indices, h, sizePatchOneRing, d_all_patches)
    tid = (threadIdx().x - 1) + (blockIdx().x - 1) * blockDim().x
    bid = blockIdx().x
    totalThreads = blockDim().x * gridDim().x
    if (tid + 1 > sizePatchOneRing)
        return nothing 
    end 
    for i in 1:h
        if (d_ModifiedPatchOneRingArray[tid+1] == d_active_patchList_indices[i,1])
            d_ModifiedPatchOneRingArray[tid+1] = 0
        end 
        # if(d_ModifiedPatchOneRingArray[tid+1] == d_active_patchArray[((tid%(amountOfTriangleinOnePatch))+1) + ((i-1)*amountOfTriangleinOnePatch)])
        #     d_ModifiedPatchOneRingArray[tid+1] = 0
        # end
    end 
    return nothing 
end

#create vtk
function createVtk(VALin,grid,a,dh)
    hf = Array{Int64,1}()
    dictVAL = Dict{Int, Float32}()
    center = 0

    for i in  1:size(getcells(grid))[1]
        for j in 1:3
            center += 1
            if getcells(grid,i).nodes[j] ∉ hf
                push!(hf, getcells(grid,i).nodes[j])
                push!(dictVAL,getcells(grid,i).nodes[j] => VALin[center])
            end
        end 
    end
    k = size(getnodes(grid))[1]
    u = fill(0.0,a[2][1][k]+1)
    for i in 1:k
        u[a[2][1][i]] = dictVAL[i]
    end
    vtk_grid("my-solutionn", dh) do vtk
        vtk_point_data(vtk, dh, u)
    end
end 

#patchFIM  
function patchFIM(all_patches, PatchOneRing, d_all_patches, d_active_patchList_indices, active_patchArray, d_active_patchArray, d_active_patchArray_includes_Neighbour, 
    d_GEO, d_VALin, d_VALout, d_NBH, d_soiV, d_soiVSum, d_VALinCopy, cellCount, d_Cv, d_C, amountOfTriangleinOnePatch, threadsPerBlock, blocksPerGrid, N, 
    sizeAllPatches, sizeActivePatchArray, sizeActivePatchArrayIncludesNeighbour, sizeActivePatchList, amountOfNeighbourPatchesinOnePatch, CH, CHv,d_rComp, lengthPatchOneRing,d_ModifiedPatchOneRingArray)

    while true
        if (amountOfNeighbourPatchesinOnePatch > 256 && ((Int(floor(size(PatchOneRing[1,:])[1]/256)+1) * size(PatchOneRing)[1]) < 1024))
            threadsPerBlock_modify = 256
            blocksPerGrid_modify =  Int(floor(size(PatchOneRing[1,:])[1]/256)+1) * size(PatchOneRing)[1]

        elseif (Int(floor(size(PatchOneRing[1,:])[1]/256)+1) * size(PatchOneRing)[1]) > 1024
            threadsPerBlock_modify = 512
            blocksPerGrid_modify =  Int(floor(size(PatchOneRing[1,:])[1]/512)+1) * size(PatchOneRing)[1]
        else
            threadsPerBlock_modify = size(PatchOneRing[1,:])[1]   
            blocksPerGrid_modify = size(PatchOneRing)[1]
        end 
       
        
        #MainUpdate
        @cuda blocks = blocksPerGrid threads = threadsPerBlock MainUpdate(d_VALin,d_VALout,d_GEO,N,threadsPerBlock,d_active_patchArray,d_NBH,cellCount,d_Cv,amountOfTriangleinOnePatch,Int(blocksPerGrid/sizeActivePatchList),d_VALinCopy,d_soiV,d_soiVSum,d_rComp)
        synchronize()
        #findall(x->x!=1000.0,d_VALout)
        @cuda blocks = blocksPerGrid threads = threadsPerBlock MainUpdate2(d_VALin,d_VALout,d_GEO,N,threadsPerBlock,d_active_patchArray,d_NBH,cellCount,d_Cv,amountOfTriangleinOnePatch,Int(blocksPerGrid/sizeActivePatchList),d_VALinCopy,d_soiV,d_soiVSum)
        synchronize()

        #CvH Hilfsvariable für die Reduktion 
        CvH = CUDA.zeros(Int,sizeActivePatchList,amountOfTriangleinOnePatch*3)
        copyto!(CvH,d_Cv)

        if (size(d_Cv[1,:])[1] > 256 && ((ceil(Int,(cld(length(CvH[1,:]),2))/256) * size(CvH)[1]) < 1024))
            threadsPerBlock_Check = 256
            blocksPerGrid_Check = ceil(Int,(cld(length(CvH[1,:]),2))/256) * size(CvH)[1] 

        elseif ((ceil(Int,(cld(length(CvH[1,:]),2))/256) * size(CvH)[1]) > 1024)
            threadsPerBlock_Check = 512
            blocksPerGrid_Check = ceil(Int,(cld(length(CvH[1,:]),2))/512) * size(CvH)[1] 
        else
            threadsPerBlock_Check = cld(length(d_Cv[1,:]),2)    
            blocksPerGrid_Check = size(d_C)[1]
        end 

        @cuda blocks = blocksPerGrid threads = threadsPerBlock MainUpdate3(d_VALin,d_VALout,d_GEO,N,threadsPerBlock,d_active_patchArray,d_NBH,cellCount,d_Cv,amountOfTriangleinOnePatch,Int(blocksPerGrid/sizeActivePatchList),d_VALinCopy,d_soiV,d_soiVSum)
        synchronize()
        copyto!(d_VALin,d_VALinCopy)
        #d_Cv
        @cuda blocks = blocksPerGrid_modify threads = threadsPerBlock_modify modify_PatchOneRing(d_ModifiedPatchOneRingArray, d_active_patchList_indices, sizeActivePatchList, lengthPatchOneRing, d_all_patches)
        synchronize()
        #print("1.")
        #display(d_active_patchList_indices)
        #findall(x->x!=0,d_ModifiedPatchOneRingArray)
        cN = CheckNeighbour(d_VALin,d_GEO,d_NBH,d_Cv,d_C,cellCount,amountOfTriangleinOnePatch,d_all_patches,PatchOneRing,sizeAllPatches,amountOfNeighbourPatchesinOnePatch,d_active_patchArray,sizeActivePatchList,d_active_patchArray_includes_Neighbour,d_VALinCopy, d_soiV,d_soiVSum,d_rComp, d_ModifiedPatchOneRingArray,CvH,threadsPerBlock_Check,blocksPerGrid_Check, d_active_patchList_indices)
        
        d_C = cN[1]
        d_Cv = cN[2]
        d_active_patchList_indices = cN[3]
        d_ModifiedPatchOneRingArray = cN[4]
        d_active_patchArray_includes_Neighbour = cN[5]
        
        uA = UpdateActiveList(d_all_patches,d_C,d_Cv,amountOfTriangleinOnePatch,length(d_active_patchList_indices), d_ModifiedPatchOneRingArray, d_active_patchArray_includes_Neighbour, sizeAllPatches, amountOfNeighbourPatchesinOnePatch, d_active_patchList_indices) 
        if uA == 0
            break
        end
        d_active_patchArray = uA[1]
        d_active_patchList_indices = uA[2]
        
        sizeActivePatchList = Int(length(d_active_patchArray)/amountOfTriangleinOnePatch)
        d_C = CUDA.fill(1,sizeActivePatchList)
        d_Cv = CUDA.fill(0,sizeActivePatchList,amountOfTriangleinOnePatch*3)
       
        d_active_patchArray_includes_Neighbour = vcat(d_active_patchArray,zeros(Int,(length(all_patches)-length(d_active_patchArray))))
        VALout = fill(1000.0f0, size(d_VALin)[1])
        d_VALout = cu(VALout)

        #threads anzahl anpassen an anzahl der nodes maxthread anzahl 1024 per block 
        if(amountOfTriangleinOnePatch > 256 && ((ceil(Int,amountOfTriangleinOnePatch/threadsPerBlock) * sizeActivePatchList) < 1024))
            threadsPerBlock = 256
            #blocksPerGrid = ceil(Int,size(active_patchArray)[1]/threadsPerBlock)
            blocksPerGrid = ceil(Int,amountOfTriangleinOnePatch/threadsPerBlock) * sizeActivePatchList

        elseif (ceil(Int,amountOfTriangleinOnePatch/threadsPerBlock) * sizeActivePatchList) > 1024
            threadsPerBlock = 512
            blocksPerGrid = ceil(Int,amountOfTriangleinOnePatch/threadsPerBlock) * sizeActivePatchList
        else
            threadsPerBlock = amountOfTriangleinOnePatch
            blocksPerGrid = sizeActivePatchList
        end 
        N = threadsPerBlock * blocksPerGrid
      
        sizeActivePatchArray = length(d_active_patchArray)
        sizeActivePatchArrayIncludesNeighbour = length(d_active_patchArray_includes_Neighbour)
        
     
        
    end
    return d_VALin    
end 



#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++Whiles and Chunks++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++#

function parallel_mergeAllTriangleNodesfromPatch_Chunk(d_all_patches_chunk,d_cells,allTriangleNodesFromPatch_Array,amountOfTriangleinOnePatch, additionalBlocksPerPatch,threadsPerBlock, i)
    #tid = (threadIdx().x - 1) 
    tid = (threadIdx().x - 1) + (blockIdx().x - 1) * blockDim().x
    bid = blockIdx().x
    totalThreads = blockDim().x * gridDim().x
    tid1 = ((tid+((i-1)*amountOfTriangleinOnePatch))%(threadsPerBlock*additionalBlocksPerPatch))
    #tid1 = ((tid+((i-1)*amountOfTriangleinOnePatch)))
    if (tid1 + 1 > amountOfTriangleinOnePatch)
        #@cuprintln("thread $tid, block $bid, totalThreads $totalThreads")
        return nothing 
    end
    bid1 = floor(Int,((bid+(i-1)*additionalBlocksPerPatch)-1)/additionalBlocksPerPatch)+1
    if d_all_patches_chunk[tid1 + 1] != 0
        allTriangleNodesFromPatch_Array[bid1, (tid1*3)+1] = d_cells[d_all_patches_chunk[tid1 + 1]].nodes[1]
        allTriangleNodesFromPatch_Array[bid1, (tid1*3)+2] = d_cells[d_all_patches_chunk[tid1 + 1]].nodes[2]
        allTriangleNodesFromPatch_Array[bid1, (tid1*3)+3] = d_cells[d_all_patches_chunk[tid1 + 1]].nodes[3]
    end
    return nothing
end   

function parallel_mergeTriangleNodesfromPatchAndUnique_Chunk(blocksPerGrid, threadsPerBlock, d_all_patches, d_cells, d_allTriangleNodesFromPatch_Array, amountOfTriangleinOnePatch, sizeAllPatches, additionalBlocksPerPatch)
    for i in 1:sizeAllPatches
        @cuda blocks = blocksPerGrid threads = threadsPerBlock parallel_mergeAllTriangleNodesfromPatch_Chunk(d_all_patches[i,:],d_cells,d_allTriangleNodesFromPatch_Array,amountOfTriangleinOnePatch, additionalBlocksPerPatch,threadsPerBlock, i)
        synchronize()
    end
    allTriangleNodesFromPatch_Array = zeros(Int, sizeAllPatches,amountOfTriangleinOnePatch*3) 
    copyto!(allTriangleNodesFromPatch_Array,d_allTriangleNodesFromPatch_Array)
    b = Array{Array{Int64},1}()
    for i in 1:sizeAllPatches
        push!(b,unique(allTriangleNodesFromPatch_Array[i,:]))
    end
    return b 
end

function parallel_create_PatchOneRing_New_Chunk(blocksPerGrid, threadsPerBlock, d_all_patches, d_cells, d_allTriangleNodesFromPatch_Array, amountOfTriangleinOnePatch, sizeAllPatches, additionalBlocksPerPatch)
    b =  parallel_mergeTriangleNodesfromPatchAndUnique_Chunk(blocksPerGrid, threadsPerBlock, d_all_patches, d_cells, d_allTriangleNodesFromPatch_Array, amountOfTriangleinOnePatch, sizeAllPatches, additionalBlocksPerPatch)
    a = Array{Int64,1}()
    d = Dict{Int64,Array{Int64,1}}()
    counterArray = Array{Int64,1}()
    for i in 1:sizeAllPatches
        #for j in b[i,1]
        counter = 0
        for ii in 1:sizeAllPatches
            indices =  findfirst(x->x in b[i,1], b[ii,1])
            if (i != ii && !isnothing(indices) && indices != size(b[ii,1])[1])
                push!(a,ii)
                counter += 1
            end 
        end 
        #end 
        #filter!(e->e≠d_all_patches[i,:],a)
        push!(counterArray,counter)
        push!(d,i=>a)
        a = Array{Int64,1}()
    end 
    d = sort(d)
    maxAmountofAddedNeighbourPatches = findmax(counterArray) 
    matrix_of_d = Array{Int64}(undef,0,(maxAmountofAddedNeighbourPatches[1]))
    for (key,value) in d
        vec_d = vec(hcat(d[key]...))
        vec_d_withZeros = vcat(vec_d,zeros(Int,(maxAmountofAddedNeighbourPatches[1]-length(vec_d))))
        matrix_of_d = vcat(matrix_of_d,reshape(vec_d_withZeros,1,(maxAmountofAddedNeighbourPatches[1])))
    end 
    return matrix_of_d
end

function parallel_initializeGEO_While(f,d_GEO,d_cells,d_nodesA,amountOfThreadsForGEO)
    tid1 = (threadIdx().x - 1) + (blockIdx().x - 1) * blockDim().x
    bid = blockIdx().x
    totalThreads = blockDim().x * gridDim().x
    #tid1 = tid+((i-1)*amountOfTriangleinOnePatch) 

    if (tid1 + 1 > amountOfThreadsForGEO)
        #@cuprintln("thread $tid, block $bid, totalThreads $totalThreads")
        return nothing 
    end
    while tid1 < amountOfThreadsForGEO
        d_GEO[(tid1*4)+1,1] = abs(calculateEdgeLength(d_nodesA[d_cells[tid1+1].nodes[1]],d_nodesA[d_cells[tid1+1].nodes[2]])[1])
        d_GEO[(tid1*4)+1,2] = abs(calculateEdgeLength(d_nodesA[d_cells[tid1+1].nodes[1]],d_nodesA[d_cells[tid1+1].nodes[2]])[2])
        d_GEO[(tid1*4)+2,1] = abs(calculateEdgeLength(d_nodesA[d_cells[tid1+1].nodes[2]],d_nodesA[d_cells[tid1+1].nodes[3]])[1])
        d_GEO[(tid1*4)+2,2] = abs(calculateEdgeLength(d_nodesA[d_cells[tid1+1].nodes[2]],d_nodesA[d_cells[tid1+1].nodes[3]])[2])
        d_GEO[(tid1*4)+3,1] = abs(calculateEdgeLength(d_nodesA[d_cells[tid1+1].nodes[3]],d_nodesA[d_cells[tid1+1].nodes[1]])[1])
        d_GEO[(tid1*4)+3,2] = abs(calculateEdgeLength(d_nodesA[d_cells[tid1+1].nodes[3]],d_nodesA[d_cells[tid1+1].nodes[1]])[2])
        d_GEO[(tid1*4)+4,1] = f
        d_GEO[(tid1*4)+4,2] = 0.0

        tid1 += totalThreads
    end 
    return nothing 
end

function parallel_initializeVAL_While(d_dictionary, d_cells, d_VAL_Array,amountOfThreadsForVAL)
    tid1 = (threadIdx().x - 1) + (blockIdx().x - 1) * blockDim().x
    totalThreads = blockDim().x * gridDim().x
    #tid1 = tid+((i-1)*amountOfTriangleinOnePatch) 
    if (tid1 + 1 > amountOfThreadsForVAL)
        #@cuprintln("thread $tid, block $bid, totalThreads $totalThreads")
        return nothing 
    end

    while tid1 <  amountOfThreadsForVAL
        d_VAL_Array[(tid1*3) + 1] = d_dictionary[d_cells[tid1 + 1].nodes[1]]
        d_VAL_Array[(tid1*3) + 2] = d_dictionary[d_cells[tid1 + 1].nodes[2]]
        d_VAL_Array[(tid1*3) + 3] = d_dictionary[d_cells[tid1 + 1].nodes[3]]

        tid1 += totalThreads
    end 
    return nothing 
end

function MainUpdate_Chunk(VALin,VALout,GEO,N,threadsPerBlock,active_patchArray,NBH,cellCount,Cv,amountOfTriangleinOnePatch,VALinCopy,soiV,soiVSum,rComp,i,blocksPerGrid)
    
    #VALin,VALout,GEO,N,threadsPerBlock,active_patchArray,NBH,cellCount,Cv,amountOfTriangleinOnePatch,VALinCopy,soiV,soiVSum,rComp,i,blocksPerGrid = d_VALin,d_VALout,d_GEO,N,threadsPerBlock,d_active_patchArray,d_NBH,cellCount,d_Cv,amountOfTriangleinOnePatch,d_VALinCopy,d_soiV,d_soiVSum,d_rComp,2,blocksPerGrid
    
    # Initialise some variables.
    tid = (threadIdx().x - 1) + (blockIdx().x - 1) * blockDim().x
    bid = blockIdx().x
    # tid = 0
    # bid = 1
    bid1 = floor(Int,(bid-1)/blocksPerGrid)+(1*i)
    totalThreads = blockDim().x * gridDim().x
    #thread = threadIdx().x - 1 
    # if(tid >= length(active_patchArray))
    #     #@cuprintln("thread $tid, block $bid, totalThreads $totalThreads")
    #     return nothing 
    # end
    
    tid1 = tid+((i-1)*amountOfTriangleinOnePatch) 
    if (tid1 + 1 > amountOfTriangleinOnePatch*(i))
        #@cuprintln("thread $tid, block $bid, totalThreads $totalThreads")
        return nothing 
    end
    #@cuprintln("thread $tid, block $bid, totalThreads $totalThreads")
    if (active_patchArray[tid1+1] == 0)
        for j in 0:2
            Cv[floor(Int,(bid1-1)/blocksPerGrid)+1, (tid1%amountOfTriangleinOnePatch)*3+1+j] = 1.0 
        end
        return nothing 
    else
        #Iterate 
        #while tid1 < N
            g11 = GEO[active_patchArray[tid1+1]*4-3,1]
            g12 = GEO[active_patchArray[tid1+1]*4-3,2]
            g21 = GEO[active_patchArray[tid1+1]*4-3+1,1]
            g22 = GEO[active_patchArray[tid1+1]*4-3+1,2]
            g31 = GEO[active_patchArray[tid1+1]*4-3+2,1]
            g32 = GEO[active_patchArray[tid1+1]*4-3+2,2]
            f = GEO[active_patchArray[tid1+1]*4-3+3,1]
            v1 = VALin[active_patchArray[tid1 + 1]*3-2]
            #d_VALin[d_active_patchArray_includes_Neighbour[7]*3-2+1]
            v2 = VALin[active_patchArray[tid1 + 1]*3-2+1]
            v3 = VALin[active_patchArray[tid1 + 1]*3-2+2]
            LocalSolverTriangle_1(g11,g12,g21,g22,g31,g32,f,v1,v2,v3,tid1,active_patchArray,VALout,VALin,rComp)   
            sync_threads()
            #reconcile-stage in t 
            #steht für die verschieden vettices im Dreieck 
            a = soiVSum[active_patchArray[tid1+1]]
            for j in 1:3
                idxx = (NBH[a+1]) #bei reconcile immer verändert den lese schritt 
                temp = VALout[idxx]
                for v in 1:soiV[(((active_patchArray[tid1+1])-1)*3)+j]
                    #hier wird sich immer ein Vertex angeschaut von dem triangle 
                    idx = (NBH[a+v])
                    if(idx != 0)
                        hVar = VALout[idx]
                        if(hVar < temp)
                            temp = hVar
                        end
                    end
                end
                #für dieses Dreiecksvertex wird der Wert verändert in dem aktuellen Dreieck wo man sich befindet mit dem thread 
                #VALout[active_patchArray[tid + 1]*3-2+(j-1)] = 0.0
                #@cuprintln("thread $(tid + 1 - totalThreads), block $bid, temp $temp")
                VALout[active_patchArray[tid1 + 1]*3-2+(j-1)] = temp 

                a += soiV[(((active_patchArray[tid1+1])-1)*3)+j]
                
            end
            #tid += totalThreads
        #end
        #sync_threads()
        #nochmal aufschreiben wie wir nbh realisieren wollen 
        #sync_threads()
        #@cuprintln("thread $index, block $stride")
        #man kann es ja so machen, dass man die werte von valin und valout vergleicht 
        #wenn Wert kleiner oder größer schreibt man 1 oder 0 in Cv-Array 
        #und die redcution ist dann einfach über alles iteriert und wenn alle 1 dann 1 wenn mindestens eins 0 dann 0 für C-Array
        #oder man macht wie im paper jeder thread hat immer zwei boolean values aus dem 1d-Array und macht eine AND operation darauf und dann werden threads halbiert 
        #und immer so weiter bis ein thread übrig bleibt
        return nothing
    end
end

function MainUpdate2_Chunk(VALin,VALout,GEO,N,threadsPerBlock,active_patchArray,NBH,cellCount,Cv,amountOfTriangleinOnePatch,VALinCopy,soiV,soiVSum,i,blocksPerGrid)
    # Initialise some variables.
    tid = (threadIdx().x - 1) + (blockIdx().x - 1) * blockDim().x
    bid = blockIdx().x
    bid1 = floor(Int,(bid-1)/blocksPerGrid)+(1*i)
    totalThreads = blockDim().x * gridDim().x
    #thread = threadIdx().x - 1 
    tid1 = tid+((i-1)*amountOfTriangleinOnePatch) 
    if (tid1 + 1 > amountOfTriangleinOnePatch*(i))
        #@cuprintln("thread $tid, block $bid, totalThreads $totalThreads")
        return nothing 
    end
    if active_patchArray[tid1+1] == 0
        #@cuprintln("thread $tid, block $bid, totalThreads $totalThreads")
        return nothing 
    else
        for j in 0:2
            #update Cv(p)
            #|| ((VALin[active_patchArray[tid + 1]*3-2+i] != VALout[active_patchArray[tid + 1]*3-2+i]) && (VALout[active_patchArray[tid + 1]*3-2+i] != 1000.0))
            if ((VALout[active_patchArray[tid1 + 1]*3-2+j] > 0.0) && (VALout[active_patchArray[tid1 + 1]*3-2+j] < 1000.0)) || VALin[active_patchArray[tid1 + 1]*3-2+j] == 0.0 
                
                #swap Valin and VALout
                #VALin[active_patchArray[tid + 1 - totalThreads]*3-2+i] = 0.0
                VALinCopy[active_patchArray[tid1 + 1]*3-2+j] = VALout[active_patchArray[tid1 + 1]*3-2+j]
                if (VALin[active_patchArray[tid1 + 1]*3-2+j] == VALinCopy[active_patchArray[tid1 + 1]*3-2+j])
                    Cv[floor(Int,(bid1-1)/blocksPerGrid)+1, (((tid1)%amountOfTriangleinOnePatch)*3)+1+j] = 1.0
                end
                #@cuprintln("thread $(tid + 1 - totalThreads), block $bid, VALin $(VALin[active_patchArray[tid + 1 - totalThreads]*3-2+i])")
                VALout[active_patchArray[tid1 + 1]*3-2+j] = VALout[active_patchArray[tid1 + 1]*3-2+j] - VALout[active_patchArray[tid1 + 1]*3-2+j]
            end
        end
        sync_threads()
        return nothing 
    end
end

function MainUpdate3_Chunk(VALin,VALout,GEO,N,threadsPerBlock,active_patchArray,NBH,cellCount,Cv,amountOfTriangleinOnePatch,VALinCopy,soiV,soiVSum,i,blocksPerGrid)
    tid2 = (threadIdx().x - 1) + (blockIdx().x - 1) * blockDim().x
    bid = blockIdx().x
    totalThreads = blockDim().x * gridDim().x
    #thread = threadIdx().x - 1 
    tid1 = tid2+((i-1)*amountOfTriangleinOnePatch) 
    if (tid1 + 1 > amountOfTriangleinOnePatch*(i))
        #@cuprintln("thread $tid, block $bid, totalThreads $totalThreads")
        return nothing 
    end
    #@cuprintln("thread $tid1, block $bid, totalThreads $totalThreads")
    if active_patchArray[tid1+1] == 0
        #@cuprintln("thread $tid, block $bid, totalThreads $totalThreads")
        return nothing 
    else
        
        while tid2 < totalThreads #hier kann die while-schleife eliminiert werden !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
            #reconcile-stage in p  
            a = soiVSum[active_patchArray[tid1+1]]
            for j in 1:3
                idxx = NBH[a+1] 
                
                temp = VALinCopy[idxx]
                for v in 1:soiV[(((active_patchArray[tid1+1])-1)*3)+j]
                    #hier wird sich immer ein Vertex angeschaut von dem triangle 
                    idx = NBH[a+v]
                    if(idx != 0)
                        hVar = VALinCopy[idx]
                        if(hVar < temp)
                            temp = hVar
                        end
                    end
                end
                #für dieses Dreiecksvertex wird der Wert verändert in dem aktuellen Dreieck wo man sich befindet mit dem thread 
                for h in 1:soiV[(((active_patchArray[tid1+1])-1)*3)+j]
                    #hier wird sich immer ein Vertex angeschaut von dem triangle 
                    idx = NBH[a+h]
                    if(idx != 0)
                        VALinCopy[idx] = temp 
                        #@cuprintln("thread $(tid2 + 1), block $bid, temp $( VALin[idx])")
                        #@cuprintln("index $idx, re $(VALout[idx])")
                    end
                end
                a += soiV[(((active_patchArray[tid1+1])-1)*3)+j]
            end
            tid2 += totalThreads
        end
        #sync_threads()

        return nothing 
    end
end

function modify_PatchOneRing_While(d_ModifiedPatchOneRingArray, d_active_patchList_indices, lengthPatchOneRing,amountOfThreadsForModify,i)
    
    tid = (threadIdx().x - 1) + (blockIdx().x - 1) * blockDim().x
    totalThreads = blockDim().x * gridDim().x
    
    if (tid + 1 > lengthPatchOneRing)
        return nothing 
    end 

    while tid < amountOfThreadsForModify
        if (d_ModifiedPatchOneRingArray[tid+1] == d_active_patchList_indices[i,1])
            d_ModifiedPatchOneRingArray[tid+1] = 0
        end 

        tid += totalThreads
    end
    return nothing 
end

function reduce_grid_atomic_Chunk(op, a, b,c,r,i)
    elements = blockDim().x*2
    thread = threadIdx().x
    block = blockIdx().x
    offset = ((block-1)%c) * elements
    
    # parallel reduction of values in a block
    d = 1
    while d < elements
        sync_threads()
        index = 2 * d * (thread-1) + 1
        @inbounds if index <= elements && offset+index+d <= r
            #@cuprintln "thread $thread: a[$(floor(Int,(block-1)/c)+1),$(offset+index)] + a[$(floor(Int,(block-1)/c)+1),$(offset+index+d)] = $(a[floor(Int,(block-1)/c)+1,offset+index]) + $(a[floor(Int,(block-1)/c)+1,offset+index+d]) = $(op(a[floor(Int,(block-1)/c)+1,offset+index], a[floor(Int,(block-1)/c)+1,offset+index+d]))"
            a[floor(Int,(block-1 + ((i-1) * c))/c)+1,offset+index] = op(a[floor(Int,(block-1 + ((i-1) * c))/c)+1,offset+index], a[floor(Int,(block-1+ ((i-1) * c))/c)+1,offset+index+d])
        end
        d *= 2
    end
    
    # atomic reduction of this block's value
    if thread == 1
        #@cuprintln "thread $thread: a[$(floor(Int,(block-1)/c)+1),$(offset + 1)] = $(a[floor(Int,(block-1)/c)+1,offset + 1])"
        # if a[floor(Int,(block-1)/c)+1,1] == 1
        #     b[floor(Int,(block-1)/c)+1] = 1
        # end
        @atomic b[floor(Int,(block-1+ ((i-1) * c))/c)+1] = op(b[floor(Int,(block-1+ ((i-1) * c))/c)+1], a[floor(Int,(block-1+ ((i-1) * c))/c)+1,offset + 1])
    end
    
    return
end

function addNeighbourPatches_indices_Chunk(C,amountOfNeighbourPatchesinOnePatch,d_active_patchList_indices,neighbourPatches_indices,d_ModifiedPatchOneRingArray,additionalBlocks, threadsPerBlock_addNeighbourPatches_indices,i)
    
    tid = (threadIdx().x - 1) + (blockIdx().x - 1) * blockDim().x
    tid1 = tid+((i-1)*amountOfNeighbourPatchesinOnePatch) 
    bid = blockIdx().x
    bid1 = floor(Int,(bid-1)/additionalBlocks)+1*i
    totalThreads = blockDim().x * gridDim().x
    if ((tid1+1) > amountOfNeighbourPatchesinOnePatch*i)
        return nothing 
    end
    if d_active_patchList_indices[bid1,1] == 0
        return nothing 
    end 
    while tid1 < totalThreads 
        if (C[bid1] == 1)
            neighbourPatches_indices[((bid1-1)*amountOfNeighbourPatchesinOnePatch)+1+(tid1%(amountOfNeighbourPatchesinOnePatch))] = d_ModifiedPatchOneRingArray[((d_active_patchList_indices[bid1,1]-1) * amountOfNeighbourPatchesinOnePatch)+1+(tid1%(amountOfNeighbourPatchesinOnePatch))]
            # if neighbourPatches_indices[((bid1-1)*amountOfNeighbourPatchesinOnePatch)+tid] != 0
            #     amountOfAddedNeighbours[tid1+1] += 1  
            # end 
            #d_active_patchArray_includes_Neighbour[(sizeActivePatchList*amountOfTriangleinOnePatch + bid*amountOfTriangleinOnePatch)+tid] = d_all_patches[d_ModifiedPatchOneRingArray[(d_active_patchList_indices[bid]-1) * amountOfNeighbourPatchesinOnePatch],tid]
        end 
        tid1 += totalThreads
    end 
    return nothing 
end

function addNeighbourToActivePatchArray_Chunk(active_patchArray_includes_Neighbour,all_patches,neighbourPatches_indices,sizeActivePatchList,amountOfTriangleinOnePatch,neighbourPatches_indices_indices,additionalBlocks,threadsPerBlock_addNeighbourToActivePatchArray,i)
    #tid = threadIdx().x
    bid = blockIdx().x
    tid = (threadIdx().x - 1) + (blockIdx().x - 1) * blockDim().x
    tid1 = tid+((i-1)*amountOfTriangleinOnePatch)
    bid1 = floor(Int,(bid-1)/additionalBlocks)+(1*i)
    totalThreads = blockDim().x * gridDim().x
    if (tid1+1 > (amountOfTriangleinOnePatch*i))
        return nothing 
    end
    while tid < totalThreads
        j = neighbourPatches_indices_indices[bid1]
        active_patchArray_includes_Neighbour[1+(tid1%amountOfTriangleinOnePatch)+((bid1-1)*amountOfTriangleinOnePatch)+(amountOfTriangleinOnePatch*sizeActivePatchList)] = all_patches[neighbourPatches_indices[j], (tid1%amountOfTriangleinOnePatch)+1]
        
        tid += totalThreads
    end 
    return nothing
end


function CheckNeighbour_Chunk(VALin,GEO,NBH,Cv,C,cellCount,amountOfTriangleinOnePatch,all_patches,PatchOneRing,sizeAllPatches,amountOfNeighbourPatchesinOnePatch,active_patchArray,sizeActivePatchList,active_patchArray_includes_Neighbour,VALinCopy,soiV,soiVSum,d_rComp,d_ModifiedPatchOneRingArray, CvH, d_active_patchList_indices, lengthPatchOneRing)

    #VALin,GEO,NBH,Cv,C,cellCount,amountOfTriangleinOnePatch,all_patches,PatchOneRing,sizeAllPatches,amountOfNeighbourPatchesinOnePatch,active_patchArray,sizeActivePatchList,active_patchArray_includes_Neighbour,VALinCopy,soiV,soiVSum,d_rComp,d_ModifiedPatchOneRingArray, CvH, d_active_patchList_indices, lengthPatchOneRing = d_VALin,d_GEO,d_NBH,d_Cv,d_C,cellCount,amountOfTriangleinOnePatch,d_all_patches,PatchOneRing,sizeAllPatches,amountOfNeighbourPatchesinOnePatch,d_active_patchArray,sizeActivePatchList,d_active_patchArray_includes_Neighbour,d_VALinCopy, d_soiV,d_soiVSum,d_rComp, d_ModifiedPatchOneRingArray,CvH, d_active_patchList_indices,lengthPatchOneRing
    
    if (size(CvH[1,:])[1] > 256 && ((ceil(Int,(cld(length(CvH[1,:]),2))/256)) <= 1024))   
        threadsPerBlock_reduce = 256
        blocksPerGrid_reduce = ceil(Int,(cld(length(CvH[1,:]),2))/256)
    elseif ((ceil(Int,(cld(length(CvH[1,:]),2))/256)> 1024) && (ceil(Int,(cld(length(CvH[1,:]),2))/512) <= 1024))
        threadsPerBlock_reduce = 512
        blocksPerGrid_reduce = ceil(Int,(cld(length(CvH[1,:]),2))/512) 
    elseif  ceil(Int,(cld(length(CvH[1,:]),2))/512) > 1024
        threadsPerBlock_reduce = 1024
        blocksPerGrid_reduce = ceil(Int,(cld(length(CvH[1,:]),2))/threadsPerBlock_reduce)
    else
        threadsPerBlock_reduce = cld(length(CvH[1,:]),2)  
        blocksPerGrid_reduce = 1
    end 

    d_neighbourPatches_indices = CUDA.fill(0,sizeActivePatchList*amountOfNeighbourPatchesinOnePatch)

    for i in 1:sizeActivePatchList
        @cuda threads=threadsPerBlock_reduce blocks=blocksPerGrid_reduce reduce_grid_atomic_Chunk(&,CvH,C,blocksPerGrid_reduce,amountOfTriangleinOnePatch*3,i)
        synchronize()
    end 
    
    #add this part is like add neigbour to active_List
    if (amountOfNeighbourPatchesinOnePatch > 256 && ((ceil(Int,amountOfNeighbourPatchesinOnePatch/256))) <= 1024)  #hier die threadanzahl anpassen 
        threadsPerBlock_addNeighbourPatches_indices = 256
        blocksPerGrid_addNeighbourPatches_indices = (ceil(Int,amountOfNeighbourPatchesinOnePatch/256)) 
    elseif ((((ceil(Int,amountOfNeighbourPatchesinOnePatch/256))) > 1024) && (((ceil(Int,amountOfNeighbourPatchesinOnePatch/512))) <= 1024))
        threadsPerBlock_addNeighbourPatches_indices = 512
        blocksPerGrid_addNeighbourPatches_indices = (ceil(Int,amountOfNeighbourPatchesinOnePatch/512)) 
    elseif  ceil(Int,amountOfNeighbourPatchesinOnePatch/512) > 1024
        threadsPerBlock_addNeighbourPatches_indices = 1024
        blocksPerGrid_addNeighbourPatches_indices = ceil(Int,amountOfNeighbourPatchesinOnePatch/threadsPerBlock_addNeighbourPatches_indices)
    else
        threadsPerBlock_addNeighbourPatches_indices = amountOfNeighbourPatchesinOnePatch
        blocksPerGrid_addNeighbourPatches_indices = 1
    end 
    
    for i in 1:size(C)[1]
        #add neigbour_indices to L
        @cuda blocks = blocksPerGrid_addNeighbourPatches_indices threads=threadsPerBlock_addNeighbourPatches_indices addNeighbourPatches_indices_Chunk(C,amountOfNeighbourPatchesinOnePatch,d_active_patchList_indices,d_neighbourPatches_indices,d_ModifiedPatchOneRingArray,blocksPerGrid_addNeighbourPatches_indices, threadsPerBlock_addNeighbourPatches_indices,i)
        synchronize()
    end 
    neighbourPatches_indices_Check = unique!(d_neighbourPatches_indices)
    neighbourPatches_indices_indices = findall(x->x!=0,neighbourPatches_indices_Check)
    lengthOfNeighbourPatches_indices_indices = length(neighbourPatches_indices_indices)
    lengthOfNewActivePatchList = size(C)[1] + lengthOfNeighbourPatches_indices_indices 
    
    if (lengthOfNeighbourPatches_indices_indices != 0)
        
        if (amountOfTriangleinOnePatch > 256 && ((ceil(Int,amountOfTriangleinOnePatch/256))) <= 1024)  #hier die threadanzahl anpassen 
            threadsPerBlock_addNeighbourToActivePatchArray = 256
            blocksPerGrid_addNeighbourToActivePatchArray = (ceil(Int,amountOfTriangleinOnePatch/256)) 
        elseif ((((ceil(Int,amountOfTriangleinOnePatch/256))) > 1024) && (((ceil(Int,amountOfTriangleinOnePatch/512))) <= 1024))
            threadsPerBlock_addNeighbourToActivePatchArray = 512
            blocksPerGrid_addNeighbourToActivePatchArray = (ceil(Int,amountOfTriangleinOnePatch/512)) 
        elseif  ceil(Int,amountOfTriangleinOnePatch/512) > 1024
            threadsPerBlock_addNeighbourToActivePatchArray = 1024
            blocksPerGrid_addNeighbourToActivePatchArray = ceil(Int,amountOfTriangleinOnePatch/threadsPerBlock_addNeighbourToActivePatchArray)
        else
            threadsPerBlock_addNeighbourToActivePatchArray = amountOfTriangleinOnePatch
            blocksPerGrid_addNeighbourToActivePatchArray = 1
        end 
    
        for i in 1:lengthOfNeighbourPatches_indices_indices
            @cuda threads=threadsPerBlock_addNeighbourToActivePatchArray blocks=blocksPerGrid_addNeighbourToActivePatchArray addNeighbourToActivePatchArray_Chunk(active_patchArray_includes_Neighbour,all_patches,neighbourPatches_indices_Check,sizeActivePatchList,amountOfTriangleinOnePatch,neighbourPatches_indices_indices,blocksPerGrid_addNeighbourToActivePatchArray, threadsPerBlock_addNeighbourToActivePatchArray,i)
            synchronize()
        end 
        
    end
 
    d_active_patchList_indices = CUDA.fill(0,lengthOfNewActivePatchList,1)
    
    amountOfThreadsForUpdateActivePatchList = size(all_patches)[1]
    blocksPerGrid_UpdateActivePatchList = 0
    threadsPerBlock_UpdateActivePatchList = 0
    for i in 10:-1:1
        if (amountOfThreadsForUpdateActivePatchList >= ((2^i) * (2^i)))
            blocksPerGrid_UpdateActivePatchList = 2^i
            threadsPerBlock_UpdateActivePatchList = 2^i 
            break;
        end 
    end 

    for i in 1:lengthOfNewActivePatchList
        @cuda blocks = blocksPerGrid_UpdateActivePatchList threads = threadsPerBlock_UpdateActivePatchList  UpdateActive_PatchList_indices_While(d_active_patchList_indices, active_patchArray_includes_Neighbour, all_patches, amountOfTriangleinOnePatch, amountOfThreadsForUpdateActivePatchList,i)
        synchronize()
    end 

    amountOfThreadsForModify = lengthPatchOneRing
    blocksPerGrid_modify = 0
    threadsPerBlock_modify = 0
    for i in 10:-1:1
        if (amountOfThreadsForModify >= ((2^i) * (2^i)))
            blocksPerGrid_modify = 2^i
            threadsPerBlock_modify = 2^i 
            break;
        end 
    end 

    for i in 1:size(d_active_patchList_indices)[1]
        @cuda blocks = blocksPerGrid_modify threads = threadsPerBlock_modify modify_PatchOneRing_While(d_ModifiedPatchOneRingArray, d_active_patchList_indices, lengthPatchOneRing,amountOfThreadsForModify,i)
        synchronize()
    end 

    #++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++#
   
    #re-initzialize 
    VALout = CUDA.fill(1000.0f0, size(VALin)[1])
    Cv1 = CUDA.zeros(Int,sizeActivePatchList,amountOfTriangleinOnePatch*3)
    copyto!(Cv1,Cv)
    global d_Cv = cu(vcat(Cv1,CUDA.zeros(Int,lengthOfNeighbourPatches_indices_indices,amountOfTriangleinOnePatch*3)))
        
    #C1 = zeros(Int,sizeActivePatchList)
    #copyto!(C1,C)
    #global d_C = cu(vcat(C1,zeros(Int,amountOfAddedNeighbours[1])))
    global d_C = CUDA.fill(1,sizeActivePatchList+lengthOfNeighbourPatches_indices_indices)


    if (amountOfTriangleinOnePatch > 256 && ((ceil(Int,amountOfTriangleinOnePatch/256))) <= 1024)  #hier die threadanzahl anpassen 
        threadsPerBlock = 256
        blocksPerGrid = (ceil(Int,amountOfTriangleinOnePatch/256)) 
    elseif ((((ceil(Int,amountOfTriangleinOnePatch/256))) > 1024) && (((ceil(Int,amountOfTriangleinOnePatch/512))) <= 1024))
        threadsPerBlock = 512
        blocksPerGrid = (ceil(Int,amountOfTriangleinOnePatch/512)) 
    elseif  ceil(Int,amountOfTriangleinOnePatch/512) > 1024
        threadsPerBlock = 1024
        blocksPerGrid = ceil(Int,amountOfTriangleinOnePatch/threadsPerBlock)
    else
        threadsPerBlock = amountOfTriangleinOnePatch
        blocksPerGrid = 1
    end 

    N = threadsPerBlock * blocksPerGrid
    

    #do MainUpdate again with including neighbour patches 
    # @cuda blocks = blocksPerGrid threads = threadsPerBlock MainUpdate(VALin,VALout,GEO,N,threadsPerBlock,active_patchArray_includes_Neighbour,NBH,cellCount,d_Cv,amountOfTriangleinOnePatch,Int(blocksPerGrid/size(d_Cv)[1]),VALinCopy)
    # synchronize()
    for i in 1:size(d_active_patchList_indices)[1]
        @cuda blocks = blocksPerGrid threads = threadsPerBlock MainUpdate_Chunk(VALin,VALout,GEO,N,threadsPerBlock,active_patchArray_includes_Neighbour,NBH,cellCount,d_Cv,amountOfTriangleinOnePatch,VALinCopy,soiV,soiVSum,d_rComp,i,blocksPerGrid)
        synchronize()
    end 
    for i in 1:size(d_active_patchList_indices)[1]
        @cuda blocks = blocksPerGrid threads = threadsPerBlock MainUpdate2_Chunk(VALin,VALout,GEO,N,threadsPerBlock,active_patchArray_includes_Neighbour,NBH,cellCount,d_Cv,amountOfTriangleinOnePatch,VALinCopy,soiV,soiVSum,i,blocksPerGrid)
        synchronize()
    end 
    for i in 1:size(d_active_patchList_indices)[1]
        @cuda blocks = blocksPerGrid threads = threadsPerBlock MainUpdate3_Chunk(VALin,VALout,GEO,N,threadsPerBlock,active_patchArray_includes_Neighbour,NBH,cellCount,d_Cv,amountOfTriangleinOnePatch,VALinCopy,soiV,soiVSum,i,blocksPerGrid)
        synchronize()
    end 
    copyto!(VALin,VALinCopy)
    #Reduction 
    #@cuda threads=cld(length(d_Cv[1,:]),2) blocks=blocksPerGrid reduce_block(&,d_Cv,d_C, amountOfTriangleinOnePatch*3)
    if (size(d_Cv[1,:])[1] > 256 && ((ceil(Int,(cld(length(d_Cv[1,:]),2))/256)) <= 1024))   
        threadsPerBlock_reduce = 256
        blocksPerGrid_reduce = ceil(Int,(cld(length(d_Cv[1,:]),2))/256)
    elseif ((ceil(Int,(cld(length(d_Cv[1,:]),2))/256)> 1024) && (ceil(Int,(cld(length(d_Cv[1,:]),2))/512) <= 1024))
        threadsPerBlock_reduce = 512
        blocksPerGrid_reduce = ceil(Int,(cld(length(d_Cv[1,:]),2))/512) 
    elseif  ceil(Int,(cld(length(d_Cv[1,:]),2))/512) > 1024
        threadsPerBlock_reduce = 1024
        blocksPerGrid_reduce = ceil(Int,(cld(length(d_Cv[1,:]),2))/threadsPerBlock_reduce)
    else
        threadsPerBlock_reduce = cld(length(d_Cv[1,:]),2)  
        blocksPerGrid_reduce = 1
    end 

    C2 = CUDA.zeros(Int,size(d_Cv)[1],amountOfTriangleinOnePatch*3)
    copyto!(C2,d_Cv)
    # @cuda threads=threadsPerBlock blocks=blocksPerGrid reduce_grid_atomic(&,d_Cv,d_C,amountOfTriangleinOnePatch*3)
    # @cuda threads=threadsPerBlock blocks=blocksPerGrid reduce_grid_atomic(&,cu(C2),d_C,Int(blocksPerGrid/size(C2)[1]),amountOfTriangleinOnePatch*3)
    # synchronize()
   
    for i in 1:size(d_C)[1]
        @cuda threads=threadsPerBlock_reduce blocks=blocksPerGrid_reduce reduce_grid_atomic_Chunk(&,C2,d_C,blocksPerGrid_reduce,amountOfTriangleinOnePatch*3,i)
        synchronize()
    end 
    return d_C, d_Cv, d_active_patchList_indices, d_ModifiedPatchOneRingArray, active_patchArray_includes_Neighbour
end

function UpdateActive_PatchArray_Chunk(NonConvergence_Indices,d_active_patchArray, d_active_patchArray_includes_Neighbour, amountOfTriangleinOnePatch,i)
    # Initialise some variables.
    tid = (threadIdx().x - 1) + (blockIdx().x - 1) * blockDim().x
    totalThreads = blockDim().x * gridDim().x
    tid1 = tid+((i-1)*amountOfTriangleinOnePatch) 
    if (tid1 + 1 > amountOfTriangleinOnePatch*i)
        return nothing 
    end
    while tid < totalThreads
        idx = floor(Int, tid1/amountOfTriangleinOnePatch)+1  
        #@cuprintln "idx $idx"
        d_active_patchArray[tid1+1] = d_active_patchArray_includes_Neighbour[((NonConvergence_Indices[idx]-1)*amountOfTriangleinOnePatch)+(tid1%amountOfTriangleinOnePatch)+1] 
        #@cuprintln "activePatchArray $(d_active_patchArray[(tid+1)])" 
        tid += totalThreads
    end
     
    return nothing
end

function UpdateActive_PatchList_indices_While(d_active_patchList_indices, d_active_patchArray, d_all_patches, amountOfTriangleinOnePatch, amountOfThreadsForUpdateActivePatchList,i)
  
    tid = (threadIdx().x - 1) + (blockIdx().x - 1) * blockDim().x
    totalThreads = blockDim().x * gridDim().x
    
    if (tid + 1 > amountOfThreadsForUpdateActivePatchList)
        return nothing 
    end

    while tid < amountOfThreadsForUpdateActivePatchList
        if (d_active_patchArray[((i-1)*amountOfTriangleinOnePatch)+1] == d_all_patches[(tid + 1),1])
            d_active_patchList_indices[i] = tid+1
        end 

        tid += totalThreads
    end 
   
    return nothing
end 


function UpdateActiveList_Chunk(d_all_patches,C,Cv,amountOfTriangleinOnePatch,sizeActivePatchList, d_ModifiedPatchOneRingArray, active_patchArray_includes_Neighbour, sizeAllPatches, amountOfNeighbourPatchesinOnePatch,d_active_patchList_indices)
    
    #d_all_patches,C,Cv,amountOfTriangleinOnePatch,sizeActivePatchList, d_ModifiedPatchOneRingArray, active_patchArray_includes_Neighbour, sizeAllPatches, amountOfNeighbourPatchesinOnePatch,d_active_patchList_indices = d_all_patches,d_C,d_Cv,amountOfTriangleinOnePatch,length(d_active_patchList_indices), d_ModifiedPatchOneRingArray, d_active_patchArray_includes_Neighbour, sizeAllPatches, amountOfNeighbourPatchesinOnePatch, d_active_patchList_indices
    
    d_neighbourPatches_indices = CUDA.fill(0,size(C)[1]*amountOfNeighbourPatchesinOnePatch)

    if (amountOfNeighbourPatchesinOnePatch > 256 && ((ceil(Int,amountOfNeighbourPatchesinOnePatch/256))) <= 1024)  #hier die threadanzahl anpassen 
        threadsPerBlock_addNeighbourPatches_indices = 256
        blocksPerGrid_addNeighbourPatches_indices = (ceil(Int,amountOfNeighbourPatchesinOnePatch/256)) 
    elseif ((((ceil(Int,amountOfNeighbourPatchesinOnePatch/256))) > 1024) && (((ceil(Int,amountOfNeighbourPatchesinOnePatch/512))) <= 1024))
        threadsPerBlock_addNeighbourPatches_indices = 512
        blocksPerGrid_addNeighbourPatches_indices = (ceil(Int,amountOfNeighbourPatchesinOnePatch/512)) 
    elseif  ceil(Int,amountOfNeighbourPatchesinOnePatch/512) > 1024
        threadsPerBlock_addNeighbourPatches_indices = 1024
        blocksPerGrid_addNeighbourPatches_indices = ceil(Int,amountOfNeighbourPatchesinOnePatch/threadsPerBlock_addNeighbourPatches_indices)
    else
        threadsPerBlock_addNeighbourPatches_indices = amountOfNeighbourPatchesinOnePatch
        blocksPerGrid_addNeighbourPatches_indices = 1
    end 

    for i in 1:size(C)[1]
        #add neigbour to L
        # @cuda blocks = blocksPerGrid_addNeighbourPatches_indices threads=threadsPerBlock_addNeighbourPatches_indices addNeighbourPatches_indices(C,amountOfNeighbourPatchesinOnePatch,d_active_patchList_indices,d_neighbourPatches_indices,d_ModifiedPatchOneRingArray,Int(blocksPerGrid_addNeighbourPatches_indices/size(C)[1]), threadsPerBlock_addNeighbourPatches_indices)
        # synchronize()
        @cuda blocks = blocksPerGrid_addNeighbourPatches_indices threads=threadsPerBlock_addNeighbourPatches_indices addNeighbourPatches_indices_Chunk(C,amountOfNeighbourPatchesinOnePatch,d_active_patchList_indices,d_neighbourPatches_indices,d_ModifiedPatchOneRingArray,blocksPerGrid_addNeighbourPatches_indices, threadsPerBlock_addNeighbourPatches_indices,i)
        synchronize()
    end 
    
    d_neighbourPatches_indices_Update = unique!(d_neighbourPatches_indices)
    neighbourPatches_indices_indices = findall(x->x!=0,d_neighbourPatches_indices_Update)
    lengthOfNeighbourPatches_indices_indices = length(neighbourPatches_indices_indices)

    
    if (lengthOfNeighbourPatches_indices_indices != 0)
        if (amountOfTriangleinOnePatch > 256 && ((ceil(Int,amountOfTriangleinOnePatch/256))) <= 1024)  #hier die threadanzahl anpassen 
            threadsPerBlock_addNeighbourToActivePatchArray = 256
            blocksPerGrid_addNeighbourToActivePatchArray = (ceil(Int,amountOfTriangleinOnePatch/256)) 
        elseif ((((ceil(Int,amountOfTriangleinOnePatch/256))) > 1024) && (((ceil(Int,amountOfTriangleinOnePatch/512))) <= 1024))
            threadsPerBlock_addNeighbourToActivePatchArray = 512
            blocksPerGrid_addNeighbourToActivePatchArray = (ceil(Int,amountOfTriangleinOnePatch/512)) 
        elseif  ceil(Int,amountOfTriangleinOnePatch/512) > 1024
            threadsPerBlock_addNeighbourToActivePatchArray = 1024
            blocksPerGrid_addNeighbourToActivePatchArray = ceil(Int,amountOfTriangleinOnePatch/threadsPerBlock_addNeighbourToActivePatchArray)
        else
            threadsPerBlock_addNeighbourToActivePatchArray = amountOfTriangleinOnePatch
            blocksPerGrid_addNeighbourToActivePatchArray = 1
        end 
        
        #hier ist ein Fehler 
        for i in 1:lengthOfNeighbourPatches_indices_indices
            @cuda threads=threadsPerBlock_addNeighbourToActivePatchArray blocks=blocksPerGrid_addNeighbourToActivePatchArray addNeighbourToActivePatchArray_Chunk(active_patchArray_includes_Neighbour,d_all_patches,d_neighbourPatches_indices_Update,sizeActivePatchList,amountOfTriangleinOnePatch,neighbourPatches_indices_indices,blocksPerGrid_addNeighbourToActivePatchArray, threadsPerBlock_addNeighbourToActivePatchArray,i)
            synchronize()
        end 
    end
    
    C1 = vcat(C,CUDA.zeros(Int,lengthOfNeighbourPatches_indices_indices))

    NonConvergence_Indices = findall(x->x==0,C1)
    d_NonConvergence_Indices = cu(NonConvergence_Indices)
    sizeNonConvergence_Indices = length(NonConvergence_Indices)
    if (sizeNonConvergence_Indices == 0)
        return 0
    end
    d_active_patchArray = CUDA.fill(0,(amountOfTriangleinOnePatch*(sizeNonConvergence_Indices)))

    if (amountOfTriangleinOnePatch > 256 && ((ceil(Int,amountOfTriangleinOnePatch/256))) <= 1024)  #hier die threadanzahl anpassen 
        threadsPerBlock_updateA = 256
        blocksPerGrid_updateA = (ceil(Int,amountOfTriangleinOnePatch/256)) 
    elseif ((((ceil(Int,amountOfTriangleinOnePatch/256))) > 1024) && (((ceil(Int,amountOfTriangleinOnePatch/512))) <= 1024))
        threadsPerBlock_updateA = 512
        blocksPerGrid_updateA = (ceil(Int,amountOfTriangleinOnePatch/512)) 
    elseif  ceil(Int,amountOfTriangleinOnePatch/512) > 1024
        threadsPerBlock_updateA = 1024
        blocksPerGrid_updateA = ceil(Int,amountOfTriangleinOnePatch/threadsPerBlock_update)
    else
        threadsPerBlock_updateA = amountOfTriangleinOnePatch
        blocksPerGrid_updateA = 1
    end 
    
    for i in 1:sizeNonConvergence_Indices
        @cuda blocks = blocksPerGrid_updateA threads = threadsPerBlock_updateA UpdateActive_PatchArray_Chunk(d_NonConvergence_Indices, d_active_patchArray, active_patchArray_includes_Neighbour, amountOfTriangleinOnePatch,i)
        synchronize()
    end 
   
   
    amountOfThreadsForUpdateActivePatchList = size(d_all_patches)[1]
    blocksPerGrid_UpdateActivePatchList = 0
    threadsPerBlock_UpdateActivePatchList = 0
    for i in 10:-1:1
        if (amountOfThreadsForUpdateActivePatchList >= ((2^i) * (2^i)))
            blocksPerGrid_UpdateActivePatchList = 2^i
            threadsPerBlock_UpdateActivePatchList = 2^i 
            break;
        end 
    end 
    d_active_patchList_indices = CUDA.fill(0,sizeNonConvergence_Indices,1)

    for i in 1:sizeNonConvergence_Indices
        @cuda blocks = blocksPerGrid_UpdateActivePatchList threads = threadsPerBlock_UpdateActivePatchList  UpdateActive_PatchList_indices_While(d_active_patchList_indices, d_active_patchArray, d_all_patches, amountOfTriangleinOnePatch, amountOfThreadsForUpdateActivePatchList,i)
        synchronize()
    end 
    
   
    return d_active_patchArray, d_active_patchList_indices
end


function patchFIM_While_Chunk(lengthAllPatches, PatchOneRing, d_all_patches, d_active_patchList_indices, d_active_patchArray, d_active_patchArray_includes_Neighbour, 
    d_GEO, d_VALin, d_VALout, d_NBH, d_soiV, d_soiVSum, d_VALinCopy, cellCount, d_Cv, d_C, amountOfTriangleinOnePatch, threadsPerBlock, blocksPerGrid, N, 
    sizeAllPatches, sizeActivePatchList, amountOfNeighbourPatchesinOnePatch, d_rComp, lengthPatchOneRing,d_ModifiedPatchOneRingArray)


    while true
        
        for i in 1:sizeActivePatchList
            #MainUpdate
            @cuda blocks = blocksPerGrid threads = threadsPerBlock MainUpdate_Chunk(d_VALin,d_VALout,d_GEO,N,threadsPerBlock,d_active_patchArray,d_NBH,cellCount,d_Cv,amountOfTriangleinOnePatch,d_VALinCopy,d_soiV,d_soiVSum,d_rComp,i,blocksPerGrid)
            synchronize()
        end

        for i in 1:sizeActivePatchList
            @cuda blocks = blocksPerGrid threads = threadsPerBlock MainUpdate2_Chunk(d_VALin,d_VALout,d_GEO,N,threadsPerBlock,d_active_patchArray,d_NBH,cellCount,d_Cv,amountOfTriangleinOnePatch,d_VALinCopy,d_soiV,d_soiVSum,i,blocksPerGrid)
            synchronize()
        end 
        #CvH Hilfsvariable für die Reduktion 
        CvH = CUDA.zeros(Int,sizeActivePatchList,amountOfTriangleinOnePatch*3)
        copyto!(CvH,d_Cv)

        for i in 1:sizeActivePatchList
            @cuda blocks = blocksPerGrid threads = threadsPerBlock MainUpdate3_Chunk(d_VALin,d_VALout,d_GEO,N,threadsPerBlock,d_active_patchArray,d_NBH,cellCount,d_Cv,amountOfTriangleinOnePatch,d_VALinCopy,d_soiV,d_soiVSum,i,blocksPerGrid)
            synchronize()
        end
        copyto!(d_VALin,d_VALinCopy)
        
        amountOfThreadsForModify = lengthPatchOneRing
        blocksPerGrid_modify = 0
        threadsPerBlock_modify = 0
        for i in 10:-1:1
            if (amountOfThreadsForModify >= ((2^i) * (2^i)))
                blocksPerGrid_modify = 2^i
                threadsPerBlock_modify = 2^i 
                break;
            end 
        end 
        for i in 1:sizeActivePatchList
            @cuda blocks = blocksPerGrid_modify threads = threadsPerBlock_modify modify_PatchOneRing_While(d_ModifiedPatchOneRingArray, d_active_patchList_indices, lengthPatchOneRing,amountOfThreadsForModify,i)
            synchronize()
        end 
        # @cuda blocks = blocksPerGrid_modify threads = threadsPerBlock_modify modify_PatchOneRing(d_ModifiedPatchOneRingArray, d_active_patchList_indices, sizeActivePatchList, lengthPatchOneRing, d_all_patches)
        # synchronize()
    
        cN = CheckNeighbour_Chunk(d_VALin,d_GEO,d_NBH,d_Cv,d_C,cellCount,amountOfTriangleinOnePatch,d_all_patches,PatchOneRing,sizeAllPatches,amountOfNeighbourPatchesinOnePatch,d_active_patchArray,sizeActivePatchList,d_active_patchArray_includes_Neighbour,d_VALinCopy, d_soiV,d_soiVSum,d_rComp, d_ModifiedPatchOneRingArray,CvH, d_active_patchList_indices,lengthPatchOneRing)
        
        d_C = cN[1]
        d_Cv = cN[2]
        d_active_patchList_indices = cN[3]
        d_ModifiedPatchOneRingArray = cN[4]
        d_active_patchArray_includes_Neighbour = cN[5]
        
        uA = UpdateActiveList_Chunk(d_all_patches,d_C,d_Cv,amountOfTriangleinOnePatch,length(d_active_patchList_indices), d_ModifiedPatchOneRingArray, d_active_patchArray_includes_Neighbour, sizeAllPatches, amountOfNeighbourPatchesinOnePatch, d_active_patchList_indices) 
        if uA == 0
            break
        end
        d_active_patchArray = uA[1]
        d_active_patchList_indices = uA[2]
        
        sizeActivePatchList = Int(length(d_active_patchArray)/amountOfTriangleinOnePatch)
        d_C = CUDA.fill(1,sizeActivePatchList)
        d_Cv = CUDA.fill(0,sizeActivePatchList,amountOfTriangleinOnePatch*3)
    
        d_active_patchArray_includes_Neighbour = vcat(d_active_patchArray,CUDA.zeros(Int,(lengthAllPatches-length(d_active_patchArray))))
        d_VALout = CUDA.fill(1000.0f0, size(d_VALin)[1])
        #d_VALout = cu(VALout)

        #threads anzahl anpassen an anzahl der nodes maxthread anzahl 1024 per block 
        if (amountOfTriangleinOnePatch > 256 && ((ceil(Int,amountOfTriangleinOnePatch/256))) <= 1024)  #hier die threadanzahl anpassen 
            threadsPerBlock = 256
            blocksPerGrid = (ceil(Int,amountOfTriangleinOnePatch/256)) 
        elseif ((((ceil(Int,amountOfTriangleinOnePatch/256))) > 1024) && (((ceil(Int,amountOfTriangleinOnePatch/512))) <= 1024))
            threadsPerBlock = 512
            blocksPerGrid = (ceil(Int,amountOfTriangleinOnePatch/512)) 
        elseif  ceil(Int,amountOfTriangleinOnePatch/512) > 1024
            threadsPerBlock = 1024
            blocksPerGrid = ceil(Int,amountOfTriangleinOnePatch/threadsPerBlock)
        else
            threadsPerBlock = amountOfTriangleinOnePatch
            blocksPerGrid = 1
        end 
        N = threadsPerBlock * blocksPerGrid
        sizeActivePatchList
        
    end
    return d_VALin    
end 
#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++Whiles and Chunks++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++#



function patchFIM_While_Chunk_Benchmarking(lengthAllPatches, PatchOneRing, d_all_patches, d_GEO, d_NBH, d_soiV, d_soiVSum, cellCount, amountOfTriangleinOnePatch, threadsPerBlock, blocksPerGrid, N, 
    sizeAllPatches, sizeActivePatchList, amountOfNeighbourPatchesinOnePatch, lengthPatchOneRing, active_patchList_indices, active_patchList, active_patchArray_includes_Neighbour, d_VAL_Array, VALout, rComp,d_VAL_ArrayCopy,CvH,CH, d_active_patchArrayCopy, d_ModifiedPatchOneRingArrayCopy)

    d_active_patchList_indices = cu(active_patchList_indices)
    d_active_patchArray = d_active_patchArrayCopy
    d_active_patchArray_includes_Neighbour = cu(active_patchArray_includes_Neighbour)
    d_ModifiedPatchOneRingArray = d_ModifiedPatchOneRingArrayCopy
   
    
  
    d_VALin = d_VAL_Array
    d_VALout = cu(VALout)
    d_VALinCopy = d_VAL_ArrayCopy
    

    d_Cv = CvH
    d_C = CH
    d_rComp = cu(rComp)
    



    VALin = patchFIM_While_Chunk(lengthAllPatches, PatchOneRing, d_all_patches, d_active_patchList_indices, d_active_patchArray, d_active_patchArray_includes_Neighbour, 
    d_GEO, d_VALin, d_VALout, d_NBH, d_soiV, d_soiVSum, d_VALinCopy, cellCount, d_Cv, d_C, amountOfTriangleinOnePatch, threadsPerBlock, blocksPerGrid, N, 
    sizeAllPatches, sizeActivePatchList, amountOfNeighbourPatchesinOnePatch, d_rComp, lengthPatchOneRing,d_ModifiedPatchOneRingArray)

    return VALin
end


function patchFIM_While_Chunk_Benchmarking1(lengthAllPatches, PatchOneRing, d_all_patches, d_GEO, d_NBH, d_soiV, d_soiVSum, cellCount, amountOfTriangleinOnePatch, threadsPerBlock, blocksPerGrid, N, 
    sizeAllPatches, sizeActivePatchList, amountOfNeighbourPatchesinOnePatch, lengthPatchOneRing, active_patchList_indices, active_patchList, active_patchArray_includes_Neighbour, d_VAL_Array, VALout, rComp,d_VAL_ArrayCopy,CvH,CH, d_active_patchArrayCopy, d_ModifiedPatchOneRingArrayCopy)

    d_active_patchList_indices = cu(active_patchList_indices)
    d_active_patchArray = d_active_patchArrayCopy
    d_active_patchArray_includes_Neighbour = cu(active_patchArray_includes_Neighbour)
    d_ModifiedPatchOneRingArray = d_ModifiedPatchOneRingArrayCopy
   
    
  
    d_VALin = d_VAL_Array
    d_VALout = cu(VALout)
    d_VALinCopy = d_VAL_ArrayCopy
    

    d_Cv = CvH
    d_C = CH
    d_rComp = cu(rComp)
    



    VALin = patchFIM_While_Chunk(lengthAllPatches, PatchOneRing, d_all_patches, d_active_patchList_indices, d_active_patchArray, d_active_patchArray_includes_Neighbour, 
    d_GEO, d_VALin, d_VALout, d_NBH, d_soiV, d_soiVSum, d_VALinCopy, cellCount, d_Cv, d_C, amountOfTriangleinOnePatch, threadsPerBlock, blocksPerGrid, N, 
    sizeAllPatches, sizeActivePatchList, amountOfNeighbourPatchesinOnePatch, d_rComp, lengthPatchOneRing,d_ModifiedPatchOneRingArray)

    return VALin
end

resultArray_4 = Array{Float64,1}()

#Hauptausführungslogik 
function main(gr)
    #Preprocessing
    
    #grid, hier festlegen wie fein das Gitter sein soll, je höher die Zahl desto feiner das Mesh 
    tri_grid = triangle_grid(750, 750)
    grid = tri_grid[1]
    a = tri_grid[2]
    dh = tri_grid[3]
    
    top = ExclusiveTopology(grid);

    #seed vertices
    seedVertices = [1]

    #speed function
    #f(x) = x/2
    f = 1
    
    #all vertices
    d_asd = CuArray{Node{2,Float64},1}(undef, size(getnodes(grid))[1])
    allVertices = getnodes(grid)
    copyto!(d_asd, allVertices)

    #seed vertices
    d_seedVertices = CuArray(seedVertices)

    d_dictionary = CUDA.fill(1000.0f0, size(getnodes(grid))[1])

    #get all cells 
    d_cells = cu(getcells(grid))
    amountOfCells = size(d_cells)[1]
    #get all nodes
    d_nodesA = cu(getnodes(grid))
   
    #Kernel 1
    #Dictionary wird initalisiert anhand der seedVertices
    if (size(seedVertices)[1] > 256 &&  floor(Int,(size(seedVertices)[1]/256)) + 1 < 1024)  #hier die threadanzahl anpassen 
        threadsPerBlock = 256
        blocksPerGrid = floor(Int,(size(seedVertices)[1]/256)) + 1
        
    elseif  floor(Int,(size(seedVertices)[1]/256)) + 1 > 1024
        threadsPerBlock = 512
        blocksPerGrid = floor(Int,(size(seedVertices)[1]/512)) + 1
    else
        threadsPerBlock = size(seedVertices)[1]
        blocksPerGrid = 1
    end 
    @cuda threads=threadsPerBlock blocks=blocksPerGrid gpu_initialization!(d_asd,d_seedVertices,d_dictionary)
    synchronize()


    #define how many Patches/Partions you want, am besten ist die partionierung mit dem vielfachen von den amount of cells
    partions = sort(gridPartioning(4,:RECURSIVE,grid))
    sizeOnePartion = Array{Int64,1}()
    for i in 1:size(partions)[1]
        push!(sizeOnePartion,size(partions[i])[1])
    end
    sizeOnePartion1 = findmax(sizeOnePartion)[1]
    partionsM = zeros(Int64, size(partions)[1], sizeOnePartion1)
    # colors = sort(Ferrite.create_coloring(grid))
    # colorsM = zeros(Int8, size(colors)[1], size(colors[1])[1])

    #Erzeugt Input-Data für patchFim 
    all_patches = convertPartionsintoMatrix(partions,partionsM,dh)
    d_all_patches = cu(all_patches)
    #all_patches = do_coloring(colors,colorsM)
    #active_patchList = Int8.(createActive_PatchList(seedVertices,colors,colorsM))
    active_patchList = Int64.(createActive_PatchList(seedVertices,partions,partionsM,grid,sizeOnePartion1))
    active_patchList_indices = Int64.(createActive_PatchList_indices(seedVertices,partions,partionsM,grid,sizeOnePartion1))
    #Device variables activelist update scheme  
    active_patchArray = vec(reshape(permutedims(active_patchList),length(active_patchList),1))
    
    active_patchArray_includes_Neighbour = vec(reshape(permutedims(active_patchList),length(active_patchList),1))
    for i in 1:(length(all_patches)-length(active_patchArray_includes_Neighbour))
        push!(active_patchArray_includes_Neighbour,0)
    end
    
    #Sizes of Device variables activelist
    amountOfTriangleinOnePatch = length(all_patches[1,:])
    sizeAllPatches = Int(length(all_patches)/length(all_patches[1,:]))
    lengthAllPatches = length(all_patches)
    sizeActivePatchArray = length(active_patchArray)
    sizeActivePatchArrayIncludesNeighbour = length(active_patchArray_includes_Neighbour)
    sizeActivePatchList = size(active_patchList)[1]

    #One-Ring Datastructure 
    if (amountOfTriangleinOnePatch > 256 && ((ceil(Int,amountOfTriangleinOnePatch/256))) <= 1024)  #hier die threadanzahl anpassen 
        threadsPerBlock = 256
        blocksPerGrid = (ceil(Int,amountOfTriangleinOnePatch/256)) 
        additionalBlocksPerPatch = (ceil(Int,amountOfTriangleinOnePatch/256))
    elseif ((((ceil(Int,amountOfTriangleinOnePatch/256))) > 1024) && (((ceil(Int,amountOfTriangleinOnePatch/512))) <= 1024))
        threadsPerBlock = 512
        blocksPerGrid = (ceil(Int,amountOfTriangleinOnePatch/512)) 
        additionalBlocksPerPatch = (ceil(Int,amountOfTriangleinOnePatch/512))
    elseif  ceil(Int,amountOfTriangleinOnePatch/512) > 1024
        threadsPerBlock = 1024
        blocksPerGrid = ceil(Int,amountOfTriangleinOnePatch/threadsPerBlock)
        additionalBlocksPerPatch = ceil(Int,amountOfTriangleinOnePatch/threadsPerBlock)
    else
        threadsPerBlock = amountOfTriangleinOnePatch
        blocksPerGrid = 1
        additionalBlocksPerPatch = 1
    end 

    d_allTriangleNodesFromPatch_Array = CUDA.zeros(Int, sizeAllPatches,amountOfTriangleinOnePatch*3)
    PatchOneRing = parallel_create_PatchOneRing_New_Chunk(blocksPerGrid, threadsPerBlock, d_all_patches, d_cells, d_allTriangleNodesFromPatch_Array, amountOfTriangleinOnePatch, sizeAllPatches, additionalBlocksPerPatch)
    lengthPatchOneRing = length(PatchOneRing)
    amountOfNeighbourPatchesinOnePatch = length(PatchOneRing[1,:])

     #Cell-assembly data structure
    #GEO  
    GEO1 = zeros(Float64, size(getcells(grid))[1]*4, 2)

    d_VAL_Array = CUDA.zeros(amountOfCells*3)
    amountOfThreadsForVAL = Int(size(d_VAL_Array)[1]/3)
    cellCount = Int(((size(d_VAL_Array)[1])/3))
    VALout = fill(1000.0f0, size(d_VAL_Array)[1])

    # durch drei weil jeder thread drei Einträge macht 
    blocksPerGridVAL = 0
    threadsPerBlockVAL = 0
    for i in 10:-1:1
        if (amountOfThreadsForVAL >= ((2^i) * (2^i)))
            blocksPerGridVAL = 2^i
            threadsPerBlockVAL = 2^i 
            break;
        end 
    end 
    @cuda blocks = blocksPerGridVAL threads = threadsPerBlockVAL parallel_initializeVAL_While(d_dictionary, d_cells, d_VAL_Array,amountOfThreadsForVAL)
    synchronize()

    d_VAL_ArrayCopy = CUDA.fill(0.0f0, size(VALout)[1])
    copyto!(d_VAL_ArrayCopy,d_VAL_Array)

    NBH = initializeNBH(grid,top)[1]
    soiV = initializeNBH(grid,top)[2]
    soiVSum = caluculateSoiVSum(soiV,grid)
    rComp = fill(1000.0, size(VALout)[1], 4) #man muss dieses vergleichsarray mehrdimensional machen wegen lese zugriffen und read zugriffen etc 
    d_NBH = cu(NBH)
    d_soiV = cu(soiV)
    d_soiVSum = cu(soiVSum)

    d_GEO = cu(GEO1)
    amountOfThreadsForGEO =  Int(size(d_GEO)[1]/4)
    # weil man 1024 10 mal durch 2 teilen kann bis es eins wird 
    # durch vier weil jeder thread vier Einträge macht 
    blocksPerGridGEO = 0
    threadsPerBlockGEO = 0
    for i in 10:-1:1
        if (amountOfThreadsForGEO >= ((2^i) * (2^i)))
            blocksPerGridGEO = 2^i
            threadsPerBlockGEO = 2^i 
            break;
        end 
    end 
    
    @cuda blocks = 512 threads = 512 parallel_initializeGEO_While(f,d_GEO,d_cells, d_nodesA,amountOfThreadsForGEO)
    synchronize() 

    N = threadsPerBlock * blocksPerGrid

    CvH =  CUDA.zeros(Int,sizeActivePatchList,amountOfTriangleinOnePatch*3)
    CH = CUDA.fill(1,sizeActivePatchList) 
    
    d_active_patchArrayCopy = cu(vec(reshape(permutedims(active_patchList),length(active_patchList),1)))
    d_ModifiedPatchOneRingArrayCopy = cu(vec(reshape((permutedims(PatchOneRing)),length(PatchOneRing),1)))  
   
    
    #Roofline Model 
    # CUDA.@profile begin 
    #     NVTX.@range "patchFIM" CUDA.@sync patchFIM_While_Chunk_Benchmarking(lengthAllPatches, PatchOneRing, d_all_patches, d_GEO, d_NBH, d_soiV, d_soiVSum, cellCount, amountOfTriangleinOnePatch, threadsPerBlock, blocksPerGrid, N, 
    #     sizeAllPatches, sizeActivePatchList, amountOfNeighbourPatchesinOnePatch, lengthPatchOneRing, active_patchList_indices, active_patchList, active_patchArray_includes_Neighbour, d_VAL_Array, VALout, rComp)

    #     NVTX.@range "patchFIM1" CUDA.@sync patchFIM_While_Chunk_Benchmarking1(lengthAllPatches, PatchOneRing, d_all_patches, d_GEO, d_NBH, d_soiV, d_soiVSum, cellCount, amountOfTriangleinOnePatch, threadsPerBlock, blocksPerGrid, N, 
    #     sizeAllPatches, sizeActivePatchList, amountOfNeighbourPatchesinOnePatch, lengthPatchOneRing, active_patchList_indices, active_patchList, active_patchArray_includes_Neighbour, d_VAL_Array, VALout, rComp)
    # end

    VALin = patchFIM_While_Chunk_Benchmarking(lengthAllPatches, PatchOneRing, d_all_patches, d_GEO, d_NBH, d_soiV, d_soiVSum, cellCount, amountOfTriangleinOnePatch, threadsPerBlock, blocksPerGrid, N, 
    sizeAllPatches, sizeActivePatchList, amountOfNeighbourPatchesinOnePatch, lengthPatchOneRing, active_patchList_indices, active_patchList, active_patchArray_includes_Neighbour, d_VAL_Array, VALout, rComp,d_VAL_ArrayCopy, CvH,CH,d_active_patchArrayCopy, d_ModifiedPatchOneRingArrayCopy)


    #Output-Datei erstellen für das Mesh 
    createVtk(VALin, grid, a, dh)

    #return findmax(VALin)
end 

#main()

VALin_4 = main(750)
r_4_1 = findmax(VALin_4)[1]

push!(resultArray_4,r_4_1)
resultArray1_4 = resultArray_4.-sqrt(8)
x = [1,1/2,1/4,1/8,1/16,1/32,1/64,1/128,1/256,1/400,1/750]
y = scatter(x, [resultArray1_4],label="",scale=:log10)

df3 = DataFrame(Error_4 = Error_4[1:11])
df_ver2 = hcat(df_ver1,df3)
using CSV
Error_4 = (resultArray1_2)
CSV.write("AlleOpt_Errors.csv", df_ver2)
push!(Error_4,(r_4 -sqrt(8)))
Error_4[11] = (r_4 -sqrt(8))
#1024x1024 optional

# BenchmarkTools.DEFAULT_PARAMETERS.seconds = 500
# t1 = @benchmark patchFIM_While_Chunk_Benchmarking(lengthAllPatches, PatchOneRing, d_all_patches, d_GEO, d_NBH, d_soiV, d_soiVSum, cellCount, amountOfTriangleinOnePatch, threadsPerBlock, blocksPerGrid, N, 
# sizeAllPatches, sizeActivePatchList, amountOfNeighbourPatchesinOnePatch, lengthPatchOneRing, active_patchList_indices, active_patchList, active_patchArray_includes_Neighbour, d_VAL_Array, VALout, rComp,d_VAL_ArrayCopy, CvH,CH,d_active_patchArrayCopy,d_ModifiedPatchOneRingArrayCopy) samples = 20
# popfirst!(t1.times)
# #all values from all four optimizations 
# #df = DataFrame(Zeitwerte_1 = (t4.times/10^6),Zeitwerte_2 = (t3.times/10^6),Zeitwerte_3 = (t2.times/10^6),Zeitwerte_4 = (t1.times/10^6))
# #dfX = DataFrame(Zeitwerte_1 = (t4.times/10^6),Zeitwerte_2 = (t3.times/10^6),Zeitwerte_4 = (t1.times/10^6))
# dfY = DataFrame(Zeitwerte_3 = (t2.times/10^6),Zeitwerte_4 = (t1.times/10^6))


# trace4 = box(dfY, y=:Zeitwerte_4, boxpoints="supectedoutliers",  boxmean=true,name = "cuPatchFIM_1.4.")
# CSV.write("FünfteMessung1_2_4_750x750.csv", dfY)

# #400x400 mit allen 
# p1 = plot([trace1,trace2,trace3,trace4], Layout(yaxis_title="Running time in [ms]", title="Regular grid: 400x400"))
# savefig(p1, "allOptimizations_400x400.png")

# #200x200 mit 1,2,4
# p2 = plot([trace1,trace2,trace4], Layout(yaxis_title="Running time in [ms]", title="Regular grid: 200x200"))
# savefig(p2, "optimizations1_2_4_200x200.png")


# 70x70 mit 1,2,4 
# p3 = plot([trace1,trace2,trace4], Layout(yaxis_title="Running time in [ms]", title="Regular grid: 70x70"))
# savefig(p3, "optimizations1_2_4_70x70.png")

#10x10 mit 1,2,4 
# p4 = plot([trace1,trace2,trace4], Layout(yaxis_title="Running time in [ms]", title="Regular grid: 10x10"))
# savefig(p4, "optimizations1_2_4_10x10.png")


##750x750 nur mit Chunk 
# p5 = plot([trace3,trace4], Layout(yaxis_title="Running time in [ms]", title="Regular grid: 750x750"))
# savefig(p5, "optimizations_750x750.png")





# @df df boxplot(:Zeitwerte, fillalpha=0.75, linewidth=2, label = "main")



# boxplot(1,t1.times)
# xs = 1
# ys = t1.times

# boxplot(xs, ys)

# @recipe(DfPlot, df) do scene
#     Attributes(
#         x = :Zeitwerte,
#         y = :B,
#         c = :C,
#         color = :red,
#         colormap = :plasma,
#         markersize = 20,
#         marker = :rect,
#         colorrange = (0,1),
#         label = "",
#     )
# end
# fig, ax, plt = scatter(rand(10,2))

# CairoMakie.activate!(type = "svg")
# fig = Figure(resolution=(600, 400)) 
# ax = Axis(fig[1, 1], xlabel = "x label", ylabel = "y label",
#     title = "Title")
# lines!(ax, 1:0.1:10, x->sin(x))
# axislegend(ax)
# save("figure.png", fig)

#++++++++++++++++++++++++++++++++++++++++++++++++++++++++++ Benchmarking ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
# Benchmarking des Preprocessings
# function Preprocessing_Benchmarking()
#     #Preprocessing

#     #grid, hier festlegen wie fein das Gitter sein soll, je höher die Zahl desto feiner das Mesh 
#     # tri_grid = triangle_grid(50,50)
#     # grid = tri_grid[1]
#     # a = tri_grid[2]
#     # dh = tri_grid[3]

#     #unstructured grid
#     u_tri_grid = unstructured_triangle_grid(3,3,fi)
#     grid = u_tri_grid[1]
#     a = u_tri_grid[2]
#     dh = u_tri_grid[3]
    
#     top = ExclusiveTopology(grid);

#     c_u_tri_grid = copyGrid(3,3,grid)
#     cGrid = c_u_tri_grid[1]
#     c_a = c_u_tri_grid[2]
#     c_dh = c_u_tri_grid[3] 
#     #obtuse Angles fixen 
#     default_amountOfCells = length(getcells(grid))
#     k = 1
#     oT = getAllObtuseTriangles(k, grid)
#     if (length(oT) != 0)
#         fixObtuseAngle2D(oT,grid,top)
#         oT = getAllObtuseTriangles(default_amountOfCells+1,grid) 
#         default_amountOfCells = length(getcells(grid))
#     end 
   
#     #seed vertices
#     seedVertices = [1]

#     #speed function
#     #f(x) = x/2
#     f = 1
    
#     #all vertices
#     d_asd = CuArray{Node{2,Float64},1}(undef, size(getnodes(grid))[1])
#     allVertices = getnodes(grid)
#     copyto!(d_asd, allVertices)

#     #seed vertices
#     d_seedVertices = CuArray(seedVertices)

#     #d_activeList = CuArray{Int}(0,1)
#     d_activeList = CUDA.fill(0,size(d_seedVertices)[1])
#     #Dictionary of Init-Values
#     #d_dictionary = CuArray{Float32}(0.0f0,size(getnodes(grid))[1])
#     d_dictionary = CUDA.fill(0.0f0, size(getnodes(grid))[1])

#     #Kernel 1
#     #Dictionary wird initalisiert anhand der seedVertices
#     blocksPerGrid = 5
#     @cuda threads=Int64(round(size(d_asd)[1]/blocksPerGrid)) blocks=blocksPerGrid gpu_initialization!(d_asd,d_seedVertices,d_activeList,d_dictionary)
#     synchronize()


#     #define how many Patches/Partions you want 
#     partions = sort(gridPartioning(4,:RECURSIVE,grid))
#     sizeOnePartion = max(size(partions[1])[1],size(partions[2])[1],size(partions[3])[1],size(partions[4])[1])
#     partionsM = zeros(Int64, size(partions)[1], sizeOnePartion)
#     # colors = sort(Ferrite.create_coloring(grid))
#     # colorsM = zeros(Int8, size(colors)[1], size(colors[1])[1])

#     #Erzeugt Input-Data für patchFim 
#     all_patches = convertPartionsintoMatrix(partions,partionsM,dh)
#     #all_patches = do_coloring(colors,colorsM)
#     #active_patchList = Int8.(createActive_PatchList(seedVertices,colors,colorsM))
#     active_patchList = Int64.(createActive_PatchList(seedVertices,partions,partionsM,grid,sizeOnePartion))

    
#     PatchOneRing = create_PatchOneRing(all_patches,grid)
    
#     #Cell-assembly data structure  
#     GEO = initializeGEO(f,grid)
#     VALin = initializeVAL(d_dictionary,grid)
#     VALout = fill(1000.0f0, size(VALin)[1])
#     NBH = initializeNBH(grid,top)[1]
#     soiV = initializeNBH(grid,top)[2]
#     soiVSum = caluculateSoiVSum(soiV,grid)

#     #Device variables 
#     d_all_patches = cu(all_patches)
#     d_active_patchList = cu(active_patchList)
#     active_patchArray = vec(reshape(permutedims(active_patchList),length(active_patchList),1))
#     d_active_patchArray = cu(vec(reshape(permutedims(active_patchList),length(active_patchList),1)))
#     active_patchArray_includes_Neighbour = vec(reshape(permutedims(active_patchList),length(active_patchList),1))
#     for i in 1:(length(all_patches)-length(active_patchArray_includes_Neighbour))
#         push!(active_patchArray_includes_Neighbour,0)
#     end
#     d_active_patchArray_includes_Neighbour = cu(active_patchArray_includes_Neighbour)

#     d_GEO = cu(GEO)
#     d_VALin = cu(VALin)
#     d_VALout = cu(VALout)
#     d_NBH = cu(NBH)
#     d_soiV = cu(soiV)
#     d_soiVSum = cu(soiVSum)
#     d_VALinCopy = CUDA.fill(0.0f0, size(VALin)[1])
#     copyto!(d_VALinCopy,cu(VALin))
    
#     cellCount = Int(((size(VALin)[1])/3))
#     d_Cv = CUDA.zeros(Int,size(active_patchList)[1],size(active_patchList[1,:])[1]*3)
#     d_C = CUDA.fill(1,size(active_patchList)[1])
    
#     amountOfTriangleinOnePatch = Int(size(d_Cv[1,:])[1]/3)
#     #threads anzahl anpassen an anzahl der nodes maxthread anzahl 1024 per block 
#     if(size(all_patches[1,:])[1] > 256)  #hier die threadanzahl anpassen 
#         threadsPerBlock = 256
#         #blocksPerGrid = ceil(Int,size(active_patchArray)[1]/threadsPerBlock)
#         blocksPerGrid = ceil(Int,amountOfTriangleinOnePatch/threadsPerBlock) * size(active_patchList)[1]
#     else
#         threadsPerBlock = size(all_patches[1,:])[1]
#         blocksPerGrid = Int64(size(active_patchArray)[1]/threadsPerBlock)
#     end 
    
#     N = threadsPerBlock * blocksPerGrid

#     sizeAllPatches = Int(length(all_patches)/length(all_patches[1,:]))
#     sizeActivePatchArray = length(active_patchArray)
#     sizeActivePatchArrayIncludesNeighbour = length(active_patchArray_includes_Neighbour)
#     sizeActivePatchList = size(active_patchList)[1]
#     amountOfNeighbourPatchesinOnePatch = length(PatchOneRing[1,:])
    
#     CH = zeros(Int,sizeAllPatches)
#     CHv = zeros(Int,sizeAllPatches,amountOfTriangleinOnePatch*3)
# end 

# function mainupdate_benchmark(d_VALin,d_VALout,d_GEO,N,threadsPerBlock,d_active_patchArray,d_NBH,cellCount,d_Cv,amountOfTriangleinOnePatch,blocksPerGrid,sizeActivePatchList,d_VALinCopy,d_soiV,d_soiVSum)
#     CUDA.@sync begin 
#         @cuda blocks = blocksPerGrid threads = threadsPerBlock MainUpdate(d_VALin,d_VALout,d_GEO,N,threadsPerBlock,d_active_patchArray,d_NBH,cellCount,d_Cv,amountOfTriangleinOnePatch,Int(blocksPerGrid/sizeActivePatchList),d_VALinCopy,d_soiV,d_soiVSum)
#     end 
#     #synchronize()
    
#     CUDA.@sync begin
#         @cuda blocks = blocksPerGrid threads = threadsPerBlock MainUpdate2(d_VALin,d_VALout,d_GEO,N,threadsPerBlock,d_active_patchArray,d_NBH,cellCount,d_Cv,amountOfTriangleinOnePatch,Int(blocksPerGrid/sizeActivePatchList),d_VALinCopy,d_soiV,d_soiVSum)
#     end
#     #synchronize()

#     CUDA.@sync begin
#         @cuda blocks = blocksPerGrid threads = threadsPerBlock MainUpdate3(d_VALin,d_VALout,d_GEO,N,threadsPerBlock,d_active_patchArray,d_NBH,cellCount,d_Cv,amountOfTriangleinOnePatch,Int(blocksPerGrid/sizeActivePatchList),d_VALinCopy,d_soiV,d_soiVSum)
#     end
#     synchronize()
# end

# function CheckNeighbour_benchmark(VALin,GEO,NBH,Cv,C,cellCount,amountOfTriangleinOnePatch,all_patches,active_patchList,PatchOneRing,sizeAllPatches,sizeActivePatchArray,sizeActivePatchArrayIncludesNeighbour,amountOfNeighbourPatchesinOnePatch,active_patchArray,sizeActivePatchList,blocksPerGrid,active_patchArray_includes_Neighbour,VALinCopy,soiV,soiVSum)
#     #hier noch die elemente entfernen 
#     ###### in eine funktion abkapseln 
    
#     ModifiedPatchOneRingArray=PatchOneRing
#     for i in active_patchArray[1:amountOfTriangleinOnePatch:end]
#         temp = remove!(vec(reshape((permutedims(ModifiedPatchOneRingArray)),length(ModifiedPatchOneRingArray),1)),i, all_patches)
#         ModifiedPatchOneRingArray = permutedims(reshape(temp,length(PatchOneRing[1,:]),size(PatchOneRing)[1]))
#     end
#     ModifiedPatchOneRingArray=vec(reshape((permutedims(ModifiedPatchOneRingArray)),length(ModifiedPatchOneRingArray),1))
#     d_ModifiedPatchOneRingArray = cu(ModifiedPatchOneRingArray)
#     OneElemBoolArray = CUDA.fill(0,sizeActivePatchList)
#     amountOfAddedNeighbours = CUDA.fill(0,1)
    
#     #CvH Hilfsvariable für die Reduktion 
#     CvH = CUDA.zeros(Int,sizeActivePatchList,amountOfTriangleinOnePatch*3)
#     copyto!(CvH,Cv)
   
    
#     if(size(all_patches[1,:])[1] > 256)
#         threadsPerBlock = 256
#         blocksPerGrid = ceil(Int,(cld(length(CvH[1,:]),2))/256) * size(CvH)[1] 
#     else
#         threadsPerBlock = cld(length(Cv[1,:]),2)    
#     end 
#     #Reduction 
#     #@cuda threads=threadsPerBlock blocks=blocksPerGrid reduce_block(&,CvH,C, amountOfTriangleinOnePatch*3)
#     #hier ist noch ein Fehler!!!!!!!!!!
#     #@cuda threads=2 blocks=8 reduce_grid_atomic(&, a, b,4,size(a[1,:])[1])
    
#     CUDA.@sync begin 
#         @cuda threads=threadsPerBlock blocks=blocksPerGrid reduce_grid_atomic(&,CvH,C,Int(blocksPerGrid/size(C)[1]),amountOfTriangleinOnePatch*3)
#         #synchronize()
#     end 
   
    
#     CUDA.@sync begin
#         #add neigbour to L
#         @cuda threads=sizeActivePatchList addNeighbourToActiveList(C,active_patchList,all_patches,d_ModifiedPatchOneRingArray,active_patchArray_includes_Neighbour,sizeAllPatches,sizeActivePatchArray,amountOfTriangleinOnePatch,sizeActivePatchArrayIncludesNeighbour,amountOfNeighbourPatchesinOnePatch,OneElemBoolArray,amountOfAddedNeighbours)
#         #synchronize()
#     end
    
#     # if C[1] == 1
#     #     return 1,active_patchArray_includes_Neighbour
#     # end

#     #re-initzialize 
#     VALout = CUDA.fill(1000.0f0, size(VALin)[1])
#     Cv1 = zeros(Int,sizeActivePatchList,amountOfTriangleinOnePatch*3)
#     copyto!(Cv1,Cv)
#     global d_Cv = cu(vcat(Cv1,zeros(Int,amountOfAddedNeighbours[1],amountOfTriangleinOnePatch*3)))
#     #C1 = zeros(Int,sizeActivePatchList)
#     #copyto!(C1,C)
#     #global d_C = cu(vcat(C1,zeros(Int,amountOfAddedNeighbours[1])))
#     global d_C = CUDA.fill(1,sizeActivePatchList+amountOfAddedNeighbours[1])
   
   
#     if(size(all_patches[1,:])[1] > 256)
#         threadsPerBlock = 256
#         blocksPerGrid = ceil(Int,amountOfTriangleinOnePatch/threadsPerBlock) * size(active_patchList)[1] + (ceil(Int,size(active_patchList[1,:])[1]/threadsPerBlock)*amountOfAddedNeighbours[1]) 
#     else
#         threadsPerBlock = size(all_patches[1,:])[1]
#         blocksPerGrid = Int64(size(active_patchArray)[1]/threadsPerBlock) + amountOfAddedNeighbours[1]    
#     end 
#     N = threadsPerBlock * blocksPerGrid
#     #do MainUpdate again with including neighbour patches 
#     # @cuda blocks = blocksPerGrid threads = threadsPerBlock MainUpdate(VALin,VALout,GEO,N,threadsPerBlock,active_patchArray_includes_Neighbour,NBH,cellCount,d_Cv,amountOfTriangleinOnePatch,Int(blocksPerGrid/size(d_Cv)[1]),VALinCopy)
#     # synchronize()
#     CUDA.@sync begin
#         @cuda blocks = blocksPerGrid threads = threadsPerBlock MainUpdate(VALin,VALout,GEO,N,threadsPerBlock,active_patchArray_includes_Neighbour,NBH,cellCount,d_Cv,amountOfTriangleinOnePatch,Int(blocksPerGrid/size(d_Cv)[1]),VALinCopy,soiV,soiVSum)
#     end
#     #synchronize()
#     CUDA.@sync begin
#         @cuda blocks = blocksPerGrid threads = threadsPerBlock MainUpdate2(VALin,VALout,GEO,N,threadsPerBlock,active_patchArray_includes_Neighbour,NBH,cellCount,d_Cv,amountOfTriangleinOnePatch,Int(blocksPerGrid/size(d_Cv)[1]),VALinCopy,soiV,soiVSum)
#     end
#     #synchronize()
#     CUDA.@sync begin
#         @cuda blocks = blocksPerGrid threads = threadsPerBlock MainUpdate3(VALin,VALout,GEO,N,threadsPerBlock,active_patchArray_includes_Neighbour,NBH,cellCount,d_Cv,amountOfTriangleinOnePatch,Int(blocksPerGrid/size(d_Cv)[1]),VALinCopy,soiV,soiVSum)
#     end
#     copyto!(VALin,VALinCopy)
#     #synchronize()
    
#     #Reduction 
#     #@cuda threads=cld(length(d_Cv[1,:]),2) blocks=blocksPerGrid reduce_block(&,d_Cv,d_C, amountOfTriangleinOnePatch*3)
#     if(size(all_patches[1,:])[1] > 256)
#         threadsPerBlock = 256
#         blocksPerGrid = ceil(Int,(cld(length(d_Cv[1,:]),2))/256) * size(d_Cv)[1]
#     else
#         threadsPerBlock = cld(length(d_Cv[1,:]),2)    
#     end 
#     CUDA.@sync begin
#         C2 = zeros(Int,size(d_Cv)[1],amountOfTriangleinOnePatch*3)
#         copyto!(C2,d_Cv)
#     end
  
#     CUDA.@sync begin
#         #@cuda threads=threadsPerBlock blocks=blocksPerGrid reduce_grid_atomic(&,d_Cv,d_C,amountOfTriangleinOnePatch*3)
#         @cuda threads=threadsPerBlock blocks=blocksPerGrid reduce_grid_atomic(&,cu(C2),d_C,Int(blocksPerGrid/size(C2)[1]),amountOfTriangleinOnePatch*3)
#        #synchronize()
#     end

#     return d_C, d_Cv
# end

# function patchFIM_benchmark(all_patches, PatchOneRing, d_all_patches, d_active_patchList, active_patchArray, d_active_patchArray, d_active_patchArray_includes_Neighbour, 
#     d_GEO, d_VALin, d_VALout, d_NBH, d_soiV, d_soiVSum, d_VALinCopy, cellCount, d_Cv, d_C, amountOfTriangleinOnePatch, threadsPerBlock, blocksPerGrid, N, 
#     sizeAllPatches, sizeActivePatchArray, sizeActivePatchArrayIncludesNeighbour, sizeActivePatchList, amountOfNeighbourPatchesinOnePatch, CH, CHv)

#     MainUp = Array{Float64,1}()
#     CheckN = Array{Float64,1}()
#     UpdateA = Array{Float64,1}()
#     while true
#         t1 = CUDA.@timed mainupdate_benchmark(d_VALin,d_VALout,d_GEO,N,threadsPerBlock,d_active_patchArray,d_NBH,cellCount,d_Cv,amountOfTriangleinOnePatch,blocksPerGrid,sizeActivePatchList,d_VALinCopy,d_soiV,d_soiVSum)
#         push!(MainUp,t1[2])
#         #synchronize()
#         copyto!(d_VALin,d_VALinCopy);
       
#         #hier muss man schauen welche codestücke man noch Parallelisieren kann 
#         #Check neighbour patches 
#         t2 = CUDA.@timed cN = CheckNeighbour_benchmark(d_VALin,d_GEO,d_NBH,d_Cv,d_C,cellCount,amountOfTriangleinOnePatch,d_all_patches,d_active_patchList,PatchOneRing,sizeAllPatches,sizeActivePatchArray,sizeActivePatchArrayIncludesNeighbour,amountOfNeighbourPatchesinOnePatch,d_active_patchArray,sizeActivePatchList,blocksPerGrid,d_active_patchArray_includes_Neighbour,d_VALinCopy, d_soiV,d_soiVSum)
#         push!(CheckN,t2[2])

#         d_C = cN[1]
#         d_Cv = cN[2]
#         #re-initzialize variables 
#         active_patchList_includes_Neighbour = permutedims(reshape(permutedims(d_active_patchArray_includes_Neighbour),(amountOfTriangleinOnePatch,Int(size(d_active_patchArray_includes_Neighbour)[1]/amountOfTriangleinOnePatch))))
        
#         t3 = @timed uA = UpdateActiveList(active_patchArray,active_patchList_includes_Neighbour,all_patches,d_C,amountOfTriangleinOnePatch,sizeAllPatches,d_Cv,CH,CHv) # hier ist ein bottleneck, lösung wäre Parallelisieren
#         push!(UpdateA,t3[2])

#         active_patchArray = uA[2]
#         active_patchList = uA[4]
#         if isempty(active_patchArray)
#             break
#         end
#         d_active_patchArray = cu(active_patchArray)
#         d_active_patchList = cu(uA[4])
#         active_patchArray_includes_Neighbour = vec(reshape(permutedims(d_active_patchList),length(d_active_patchList),1))
#         for i in 1:(length(all_patches)-length(active_patchArray_includes_Neighbour))
#             push!(active_patchArray_includes_Neighbour,0)
#         end
#         d_active_patchArray_includes_Neighbour = cu(active_patchArray_includes_Neighbour)
#         VALout = fill(1000.0f0, size(VALin)[1])
#         d_VALout = cu(VALout)

#         #threads anzahl anpassen an anzahl der nodes maxthread anzahl 1024 per block 
#         if(size(all_patches[1,:])[1] > 256)
#             threadsPerBlock = 256
#             #blocksPerGrid = ceil(Int,size(active_patchArray)[1]/threadsPerBlock)
#             blocksPerGrid = ceil(Int,amountOfTriangleinOnePatch/threadsPerBlock) * size(active_patchList)[1]
#         else
#             threadsPerBlock = size(all_patches[1,:])[1]
#             blocksPerGrid = Int64(size(active_patchArray)[1]/threadsPerBlock)
#         end 
#         N = threadsPerBlock * blocksPerGrid
      
#         CH = uA[1]
#         CHv = uA[3]
#         d_C = uA[5]
#         d_Cv = uA[6]
       
#         sizeActivePatchArray = length(active_patchArray)
#         sizeActivePatchArrayIncludesNeighbour = length(active_patchArray_includes_Neighbour)
#         sizeActivePatchList = size(uA[4])[1]
        
        
#     end
#     return d_VALin, MainUp, CheckN, UpdateA
# end 

# function main_benchmark()
#     #Preprocessing

#     #grid, hier festlegen wie fein das Gitter sein soll, je höher die Zahl desto feiner das Mesh 
#     # tri_grid = triangle_grid(50,50)
#     # grid = tri_grid[1]
#     # a = tri_grid[2]
#     # dh = tri_grid[3]

#     #unstructured grid
#     u_tri_grid = unstructured_triangle_grid(20,20,fi)
#     grid = u_tri_grid[1]
#     a = u_tri_grid[2]
#     dh = u_tri_grid[3]
    
#     top = ExclusiveTopology(grid);

#     c_u_tri_grid = copyGrid(20,20,grid)
#     cGrid = c_u_tri_grid[1]
#     c_a = c_u_tri_grid[2]
#     c_dh = c_u_tri_grid[3] 
#     #obtuse Angles fixen 
#     default_amountOfCells = length(getcells(grid))
#     k = 1
#     oT = getAllObtuseTriangles(k, grid)
#     if (length(oT) != 0)
#         fixObtuseAngle2D(oT,grid,top)
#         oT = getAllObtuseTriangles(default_amountOfCells+1,grid) 
#         default_amountOfCells = length(getcells(grid))
#     end 
   
#     #seed vertices
#     seedVertices = [1]

#     #speed function
#     #f(x) = x/2
#     f = 1
    
#     #all vertices
#     d_asd = CuArray{Node{2,Float64},1}(undef, size(getnodes(grid))[1])
#     allVertices = getnodes(grid)
#     copyto!(d_asd, allVertices)

#     #seed vertices
#     d_seedVertices = CuArray(seedVertices)

#     #d_activeList = CuArray{Int}(0,1)
#     d_activeList = CUDA.fill(0,size(d_seedVertices)[1])
#     #Dictionary of Init-Values
#     #d_dictionary = CuArray{Float32}(0.0f0,size(getnodes(grid))[1])
#     d_dictionary = CUDA.fill(0.0f0, size(getnodes(grid))[1])

#     #Kernel 1
#     #Dictionary wird initalisiert anhand der seedVertices
#     blocksPerGrid = 20
#     @cuda threads=Int64(round(size(d_asd)[1]/blocksPerGrid)) blocks=blocksPerGrid gpu_initialization!(d_asd,d_seedVertices,d_activeList,d_dictionary)
#     synchronize()


#     #define how many Patches/Partions you want 
#     partions = sort(gridPartioning(4,:RECURSIVE,grid))
#     sizeOnePartion = max(size(partions[1])[1],size(partions[2])[1],size(partions[3])[1],size(partions[4])[1])
#     partionsM = zeros(Int64, size(partions)[1], sizeOnePartion)
#     # colors = sort(Ferrite.create_coloring(grid))
#     # colorsM = zeros(Int8, size(colors)[1], size(colors[1])[1])

#     #Erzeugt Input-Data für patchFim 
#     all_patches = convertPartionsintoMatrix(partions,partionsM,dh)
#     #all_patches = do_coloring(colors,colorsM)
#     #active_patchList = Int8.(createActive_PatchList(seedVertices,colors,colorsM))
#     active_patchList = Int64.(createActive_PatchList(seedVertices,partions,partionsM,grid,sizeOnePartion))

    
#     PatchOneRing = create_PatchOneRing(all_patches,grid)
    
#     #Cell-assembly data structure  
#     GEO = initializeGEO(f,grid)
#     VALin = initializeVAL(d_dictionary,grid)
#     VALout = fill(1000.0f0, size(VALin)[1])
#     NBH = initializeNBH(grid,top)[1]
#     soiV = initializeNBH(grid,top)[2]
#     soiVSum = caluculateSoiVSum(soiV,grid)

#     #Device variables 
#     d_all_patches = cu(all_patches)
#     d_active_patchList = cu(active_patchList)
#     active_patchArray = vec(reshape(permutedims(active_patchList),length(active_patchList),1))
#     d_active_patchArray = cu(vec(reshape(permutedims(active_patchList),length(active_patchList),1)))
#     active_patchArray_includes_Neighbour = vec(reshape(permutedims(active_patchList),length(active_patchList),1))
#     for i in 1:(length(all_patches)-length(active_patchArray_includes_Neighbour))
#         push!(active_patchArray_includes_Neighbour,0)
#     end
#     d_active_patchArray_includes_Neighbour = cu(active_patchArray_includes_Neighbour)

#     d_GEO = cu(GEO)
#     d_VALin = cu(VALin)
#     d_VALout = cu(VALout)
#     d_NBH = cu(NBH)
#     d_soiV = cu(soiV)
#     d_soiVSum = cu(soiVSum)
#     d_VALinCopy = CUDA.fill(0.0f0, size(VALin)[1])
#     copyto!(d_VALinCopy,cu(VALin))
    
#     cellCount = Int(((size(VALin)[1])/3))
#     d_Cv = CUDA.zeros(Int,size(active_patchList)[1],size(active_patchList[1,:])[1]*3)
#     d_C = CUDA.fill(1,size(active_patchList)[1])
    
#     amountOfTriangleinOnePatch = Int(size(d_Cv[1,:])[1]/3)
#     #threads anzahl anpassen an anzahl der nodes maxthread anzahl 1024 per block 
#     if(size(all_patches[1,:])[1] > 256)  #hier die threadanzahl anpassen 
#         threadsPerBlock = 256
#         #blocksPerGrid = ceil(Int,size(active_patchArray)[1]/threadsPerBlock)
#         blocksPerGrid = ceil(Int,amountOfTriangleinOnePatch/threadsPerBlock) * size(active_patchList)[1]
#     else
#         threadsPerBlock = size(all_patches[1,:])[1]
#         blocksPerGrid = Int64(size(active_patchArray)[1]/threadsPerBlock)
#     end 
    
#     N = threadsPerBlock * blocksPerGrid

#     sizeAllPatches = Int(length(all_patches)/length(all_patches[1,:]))
#     sizeActivePatchArray = length(active_patchArray)
#     sizeActivePatchArrayIncludesNeighbour = length(active_patchArray_includes_Neighbour)
#     sizeActivePatchList = size(active_patchList)[1]
#     amountOfNeighbourPatchesinOnePatch = length(PatchOneRing[1,:])
    
#     CH = zeros(Int,sizeAllPatches)
#     CHv = zeros(Int,sizeAllPatches,amountOfTriangleinOnePatch*3)

#     #Hauptalgorithmus 
#     results = patchFIM_benchmark(all_patches, PatchOneRing, d_all_patches, d_active_patchList, active_patchArray, d_active_patchArray, d_active_patchArray_includes_Neighbour, 
#     d_GEO, d_VALin, d_VALout, d_NBH, d_soiV, d_soiVSum, d_VALinCopy, cellCount, d_Cv, d_C, amountOfTriangleinOnePatch, threadsPerBlock, blocksPerGrid, N, 
#     sizeAllPatches, sizeActivePatchArray, sizeActivePatchArrayIncludesNeighbour, sizeActivePatchList, amountOfNeighbourPatchesinOnePatch, CH, CHv);
    
    
#     #Profiling through Nvidia Nsight Systems 
#     # CUDA.@profile patchFIM(all_patches, PatchOneRing, VALin, 
#     # d_all_patches, d_active_patchList, active_patchArray, d_active_patchArray, d_active_patchArray_includes_Neighbour, 
#     # d_GEO, d_VALin, d_VALout, d_NBH, d_soiV, d_soiVSum, d_VALinCopy, cellCount, d_Cv, d_C, amountOfTriangleinOnePatch, threadsPerBlock, blocksPerGrid, N, 
#     # sizeAllPatches, sizeActivePatchArray, sizeActivePatchArrayIncludesNeighbour, sizeActivePatchList, amountOfNeighbourPatchesinOnePatch, CH, CHv)

#     #Output-Datei erstellen für das Mesh 
#     #createVtk(VALin, cGrid, c_a, c_dh)
#     return results
# end 

# 1. Benchmarking Preprocessing 
# io = IOContext(stdout, :histmin=>5000000, :histmax=>50000000, :logbins=>true)
# b = @benchmark Preprocessing_Benchmark() gctrial=true seconds=5;
# show(io, MIME("text/plain"), b)

#2. Benchmarking main()
# io = IOContext(stdout, :histmin=>30000000, :histmax=>80000000, :logbins=>true)
# b = @benchmark main() gctrial=true seconds=5;
# show(io, MIME("text/plain"), b)

#3. Benchmarking patchFIM: Important functions
# results = main_benchmark()
# VALin = results[1]
# MainUp = results[2]
# CheckN = results[3]
# UpdateA = results[4]
# TotalTimeMainUp = sum(MainUp)
# TotaltimeCheckN = sum(CheckN)
# TotaltimeUpdate = sum(UpdateA)

# #Plotten der results
# #X: Anzahl Ausführungen, Y: Zeit pro Ausführung
# #Plot 1: Mainup
# a = scatter([MainUp,CheckN,UpdateA],label="")

# plot!([MainUp], title="Benchmarking results: PatchFIM", label= "MainUp", marker = "o",markersize= 4, legendfont=font(7))
# scatter!([0],[0], label=" ", ms=0, mc=:white, msc=:white)
# plot!([CheckN], title="Benchmarking results: PatchFIM", label= "CheckN", marker = "o",markersize= 4, legendfont=font(7))
# scatter!([0],[0], label=" ", ms=0, mc=:white, msc=:white)
# plot!([UpdateA], title="Benchmarking results: PatchFIM", label= "UpdateA", marker = "o",markersize= 4, legendfont=font(7))


# xlabel!("Execution")
# ylabel!("Time/Execution")



# getBytes(x::DataType) = sizeof(x);

# function getBytes(x)
#    total = 0;
#    fieldNames = fieldnames(typeof(x));
#    if fieldNames == []
#       return sizeof(x);
#    else
#      for fieldName in fieldNames
#         total += getBytes(getfield(x,fieldName));
#      end
#      return total;
#    end
# end

