#Erste Optimierung cuPatchFIM_2D.jl 
include("../gridMod2D.jl")
include("../triangleMod2D.jl")

using Ferrite,CUDA, Test
using ForwardDiff
using Roots
using RootSolvers
using Plots
using FerriteGmsh
using BenchmarkTools
using IntervalArithmetic, IntervalRootFinding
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

#initialisiert GEO
function initializeGEO(f,grid)
    GEO = zeros(Float64, 0, 2)
    for t in 1:size(getcells(grid))[1] 
        GEO = vcat(GEO, reshape(hcat(abs.(calculateEdgeLength(getnodes(grid, getcells(grid)[t].nodes[1]), getnodes(grid,getcells(grid)[t].nodes[2])))),1,2))
        GEO = vcat(GEO, reshape(hcat(abs.(calculateEdgeLength(getnodes(grid, getcells(grid)[t].nodes[2]), getnodes(grid,getcells(grid)[t].nodes[3])))),1,2))
        GEO = vcat(GEO, reshape(hcat(abs.(calculateEdgeLength(getnodes(grid, getcells(grid)[t].nodes[3]), getnodes(grid,getcells(grid)[t].nodes[1])))),1,2))
        GEO = vcat(GEO,reshape([f,0.0],1,2))
    end
    return GEO
end

#Parallelized GEO 
function parallel_initializeGEO(f,d_GEO,d_cells, d_nodesA, amountOfCells)
    tid = (threadIdx().x - 1) + (blockIdx().x - 1) * blockDim().x
    bid = blockIdx().x
    totalThreads = blockDim().x * gridDim().x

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

#initialisiert VAL 
function initializeVAL(d_dictionary,grid)
    VAL = Array{Float32,1}()
    for t in 1:size(getcells(grid))[1]
        for n in getcells(grid)[t].nodes
            push!(VAL,d_dictionary[n])
        end
    end
    return VAL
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

# Einen Stream auf einen Wert reduzieren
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
        CUDA.@atomic b[floor(Int,(block-1)/c)+1] = op(b[floor(Int,(block-1)/c)+1], a[floor(Int,(block-1)/c)+1,offset + 1])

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

#hier wieder mit not in arbeiten, fehler behoben mit den arrays hat nur parameter gefehlt
function addNeighbourToActiveList(C,active_patchArray,all_patches,ModifiedPatchOneRingArray,active_patchArray_includes_Neighbour,sizeAllPatches,sizeActivePatchArray,amountOfTriangleinOnePatch,sizeActivePatchArrayIncludesNeighbour,amountOfNeighbourPatchesinOnePatch,OneElemBoolArray,amountOfAddedNeighbours)
    # Initialise some variables.
    tid = threadIdx().x
    #totalThreads = blockDim().x * gridDim().x
    for i in 1:sizeAllPatches
        if(active_patchArray[((tid-1)*amountOfTriangleinOnePatch)+1] == all_patches[i])
            if(C[tid] == 1)
                for k in 1+sizeActivePatchArray:amountOfTriangleinOnePatch:sizeActivePatchArrayIncludesNeighbour
                    for j in 1:amountOfTriangleinOnePatch:amountOfNeighbourPatchesinOnePatch
                        #push to active_patchArray
                        if ((ModifiedPatchOneRingArray[(((i*amountOfNeighbourPatchesinOnePatch)-amountOfNeighbourPatchesinOnePatch)+j)] ∉ active_patchArray_includes_Neighbour) && (ModifiedPatchOneRingArray[(((i*amountOfNeighbourPatchesinOnePatch)-amountOfNeighbourPatchesinOnePatch)+j)] != 0))
                            OneElemBoolArray[tid] += 1
                        else
                            OneElemBoolArray[tid] += 0
                        end
                        if(OneElemBoolArray[tid] == 1)
                            for v in 0:(amountOfTriangleinOnePatch-1)
                                active_patchArray_includes_Neighbour[k+v] = ModifiedPatchOneRingArray[(((i*amountOfNeighbourPatchesinOnePatch)-amountOfNeighbourPatchesinOnePatch)+j)+v]
                            end 
                            #active_patchArray_includes_Neighbour[k+1] = ModifiedPatchOneRingArray[(((i*amountOfNeighbourPatchesinOnePatch)-amountOfNeighbourPatchesinOnePatch)+j)+1]
                            OneElemBoolArray[tid] -= 1
                            amountOfAddedNeighbours[1] += 1
                            k += amountOfTriangleinOnePatch
                        end 
                    end 
                end
            end 
        end
    end
    return nothing 
end

#reduce_grid nochmal überprüfen 
function CheckNeighbour(VALin, GEO, NBH, Cv, C, cellCount, amountOfTriangleinOnePatch, all_patches, PatchOneRing, sizeAllPatches, sizeActivePatchArray, sizeActivePatchArrayIncludesNeighbour, amountOfNeighbourPatchesinOnePatch, active_patchArray, sizeActivePatchList, blocksPerGrid, active_patchArray_includes_Neighbour, VALinCopy, soiV, soiVSum, d_rComp, d_ModifiedPatchOneRingArray, OneElemBoolArray, amountOfAddedNeighbours, CvH, threadsPerBlock, blocksPerGrid_reduce)
    # Reduktion auf der GPU
    @cuda threads=threadsPerBlock blocks=blocksPerGrid reduce_grid_atomic(&, CvH, C, Int32(blocksPerGrid / size(C)[1]), Int32(amountOfTriangleinOnePatch * 3))
    synchronize()

    # Nachbarn zur aktiven Liste hinzufügen
    @cuda threads=sizeActivePatchList addNeighbourToActiveList(C, active_patchArray, all_patches, d_ModifiedPatchOneRingArray, active_patchArray_includes_Neighbour, sizeAllPatches, sizeActivePatchArray, amountOfTriangleinOnePatch, sizeActivePatchArrayIncludesNeighbour, amountOfNeighbourPatchesinOnePatch, OneElemBoolArray, amountOfAddedNeighbours)
    synchronize()

    # Reinitialisierung von VALout und d_Cv
    VALout = CUDA.fill(1000.0f0, size(VALin)[1])
    Cv1 = zeros(Int, sizeActivePatchList, amountOfTriangleinOnePatch * 3)
    copyto!(Cv1, Cv)

    # Kopieren von `amountOfAddedNeighbours` auf die CPU
    amountOfAddedNeighbours_host = Array(amountOfAddedNeighbours)

    # Aktualisierung von d_Cv
    global d_Cv = cu(vcat(Cv1, zeros(Int, amountOfAddedNeighbours_host[1], amountOfTriangleinOnePatch * 3)))

    # Aktualisierung von d_C
    global d_C = CUDA.fill(1, sizeActivePatchList + amountOfAddedNeighbours_host[1])

    # Berechnung von threadsPerBlock und blocksPerGrid
    if (size(all_patches[1, :])[1] > 256) && ((ceil(Int, amountOfTriangleinOnePatch / threadsPerBlock) * sizeActivePatchList + (ceil(Int, amountOfTriangleinOnePatch / threadsPerBlock) * amountOfAddedNeighbours_host[1])) < 1024)
        threadsPerBlock = 256
        blocksPerGrid = ceil(Int, amountOfTriangleinOnePatch / threadsPerBlock) * sizeActivePatchList + (ceil(Int, amountOfTriangleinOnePatch / threadsPerBlock) * amountOfAddedNeighbours_host[1])
    elseif (ceil(Int, amountOfTriangleinOnePatch / threadsPerBlock) * sizeActivePatchList + (ceil(Int, amountOfTriangleinOnePatch / threadsPerBlock) * amountOfAddedNeighbours_host[1])) > 1024
        threadsPerBlock = 512
        blocksPerGrid = ceil(Int, amountOfTriangleinOnePatch / threadsPerBlock) * sizeActivePatchList + (ceil(Int, amountOfTriangleinOnePatch / threadsPerBlock) * amountOfAddedNeighbours_host[1])
    else
        threadsPerBlock = size(all_patches[1, :])[1]
        blocksPerGrid = Int64(size(active_patchArray)[1] / threadsPerBlock) + amountOfAddedNeighbours_host[1]
    end

    N = threadsPerBlock * blocksPerGrid

    # MainUpdate mit Nachbarn
    @cuda blocks=blocksPerGrid threads=threadsPerBlock MainUpdate(VALin, VALout, GEO, N, threadsPerBlock, active_patchArray_includes_Neighbour, NBH, cellCount, d_Cv, amountOfTriangleinOnePatch, Int(blocksPerGrid / (sizeActivePatchList + amountOfAddedNeighbours_host[1])), VALinCopy, soiV, soiVSum, d_rComp)
    synchronize()

    @cuda blocks=blocksPerGrid threads=threadsPerBlock MainUpdate2(VALin, VALout, GEO, N, threadsPerBlock, active_patchArray_includes_Neighbour, NBH, cellCount, d_Cv, amountOfTriangleinOnePatch, Int(blocksPerGrid / (sizeActivePatchList + amountOfAddedNeighbours_host[1])), VALinCopy, soiV, soiVSum)
    synchronize()

    @cuda blocks=blocksPerGrid threads=threadsPerBlock MainUpdate3(VALin, VALout, GEO, N, threadsPerBlock, active_patchArray_includes_Neighbour, NBH, cellCount, d_Cv, amountOfTriangleinOnePatch, Int(blocksPerGrid / (sizeActivePatchList + amountOfAddedNeighbours_host[1])), VALinCopy, soiV, soiVSum)
    synchronize()

    # Kopieren von VALinCopy zurück nach VALin
    copyto!(VALin, VALinCopy)

    # Reduktion erneut durchführen
    if (size(all_patches[1, :])[1] > 256) && ((ceil(Int, (cld(length(d_Cv[1, :]), 2)) / 256) * size(d_Cv)[1]) < 1024)
        threadsPerBlock = 256
        blocksPerGrid = ceil(Int, (cld(length(d_Cv[1, :]), 2)) / 256) * size(d_Cv)[1]
    elseif ((ceil(Int, (cld(length(d_Cv[1, :]), 2)) / 256) * size(d_Cv)[1]) > 1024)
        threadsPerBlock = 512
        blocksPerGrid = ceil(Int, (cld(length(d_Cv[1, :]), 2)) / 512) * size(d_Cv)[1]
    else
        blocksPerGrid = size(d_C)[1]
        threadsPerBlock = cld(length(d_Cv[1, :]), 2)
    end

    C2 = zeros(Int, size(d_Cv)[1], amountOfTriangleinOnePatch * 3)
    copyto!(C2, d_Cv)

    @cuda threads=threadsPerBlock blocks=blocksPerGrid reduce_grid_atomic(&, cu(C2), d_C, Int(blocksPerGrid / size(C2)[1]), amountOfTriangleinOnePatch * 3)
    synchronize()

    return d_C, d_Cv
end

function UpdateActive_PatchArray(NonConvergence_Indices,sizeNonConvergence_Indices,d_active_patchArray, d_active_patchArray_includes_Neighbour, amountOfTriangleinOnePatch,N)
    # Initialise some variables.
    tid = (threadIdx().x - 1) + (blockIdx().x - 1) * blockDim().x
    bid = blockIdx().x
    totalThreads = blockDim().x * gridDim().x
    
    if (tid + 1 > size(d_active_patchArray)[1])
        return nothing 
    end
    idx = floor(Int, tid/amountOfTriangleinOnePatch)+1  
    d_active_patchArray[tid+1] = d_active_patchArray_includes_Neighbour[((NonConvergence_Indices[idx]-1)*amountOfTriangleinOnePatch)+(tid%amountOfTriangleinOnePatch)+1]    
    return nothing
end

#UpdateActiveList
function UpdateActiveList(all_patches, C, Cv, amountOfTriangleinOnePatch, sizeActivePatchList, active_patchArray, d_ModifiedPatchOneRingArray, active_patchArray_includes_Neighbour, sizeAllPatches, sizeActivePatchArray, sizeActivePatchArrayIncludesNeighbour, amountOfNeighbourPatchesinOnePatch, OneElemBoolArray, amountOfAddedNeighbours)
    # Initialisierung
    OneElemBoolArray .= CUDA.fill(0, sizeActivePatchList)
    amountOfAddedNeighbours .= CUDA.fill(0, 1)

    # Nachbarn zur aktiven Liste hinzufügen
    @cuda threads=sizeActivePatchList addNeighbourToActiveList(C, active_patchArray, all_patches, d_ModifiedPatchOneRingArray, active_patchArray_includes_Neighbour, sizeAllPatches, sizeActivePatchArray, amountOfTriangleinOnePatch, sizeActivePatchArrayIncludesNeighbour, amountOfNeighbourPatchesinOnePatch, OneElemBoolArray, amountOfAddedNeighbours)
    synchronize()

    # Kopieren von `amountOfAddedNeighbours` auf die CPU
    amountOfAddedNeighbours_host = Array(amountOfAddedNeighbours)

    # Aktualisierung von C
    C = cu(vcat(C, zeros(Int, amountOfAddedNeighbours_host[1])))

    # Finden der Nicht-Konvergenz-Indizes
    NonConvergence_Indices = findall(isequal(0), C)
    sizeNonConvergence_Indices = length(NonConvergence_Indices)
    if sizeNonConvergence_Indices == 0
        return 0
    end

    # Initialisierung von `d_active_patchArray`
    d_active_patchArray = CuArray{Int}(undef, amountOfTriangleinOnePatch * sizeNonConvergence_Indices)

    # Berechnung von threadsPerBlock und blocksPerGrid
    if (amountOfTriangleinOnePatch > 256) && ((Int(floor(amountOfTriangleinOnePatch / 256) + 1) * sizeNonConvergence_Indices) < 1024)
        threadsPerBlock_update = 256
        blocksPerGrid_update = Int(floor(amountOfTriangleinOnePatch / 256) + 1) * sizeNonConvergence_Indices
    elseif (Int(floor(amountOfTriangleinOnePatch / 256) + 1) * sizeNonConvergence_Indices) > 1024
        threadsPerBlock_update = 512
        blocksPerGrid_update = Int(floor(amountOfTriangleinOnePatch / 512) + 1) * sizeNonConvergence_Indices
    else
        threadsPerBlock_update = amountOfTriangleinOnePatch
        blocksPerGrid_update = sizeNonConvergence_Indices
    end

    N = threadsPerBlock_update * blocksPerGrid_update

    # Parallelisierte Aktualisierung der aktiven Patch-Liste
    @cuda blocks=blocksPerGrid_update threads=threadsPerBlock_update UpdateActive_PatchArray(NonConvergence_Indices, sizeNonConvergence_Indices, d_active_patchArray, active_patchArray_includes_Neighbour, amountOfTriangleinOnePatch, N)
    synchronize()

    return d_active_patchArray
end

#modify PatchOneRing, that all triangles from active PatchList are removed, that there are not doubled data in active_patchArray_includes_Neighbour
function modify_PatchOneRing(d_ModifiedPatchOneRingArray, d_active_patchArray, amountOfTriangleinOnePatch, h, sizePatchOneRing)
    tid = (threadIdx().x - 1) + (blockIdx().x - 1) * blockDim().x
    bid = blockIdx().x
    totalThreads = blockDim().x * gridDim().x
    if (tid + 1 > sizePatchOneRing)
        return nothing 
    end 
    for i in 1:h
        if(d_ModifiedPatchOneRingArray[tid+1] == d_active_patchArray[((tid%(amountOfTriangleinOnePatch))+1) + ((i-1)*amountOfTriangleinOnePatch)])
            d_ModifiedPatchOneRingArray[tid+1] = 0
        end
    end 
    return nothing 
end

#Test-function für GEO, Flächeninhalt wird berechnet und muss nahe 4.0 sein und kleiner sein 
function calculateAreaOfTriangle(GEO, cGrid)
    b = Array{Float64,1}()

    for i in 1:4:((size(cGrid.cells)[1])*4)
        #angle = getAngleFromCurrentVertex(Int(triangleIdx),a[1],grid)
        geo1 = GEO[i,1]
        geo2 = GEO[i,2]
        geo3 = sqrt((geo1^2) + (geo2^2))
        geo4 = GEO[i+1,1]
        geo5 = GEO[i+1,2]
        geo6 = sqrt((geo4^2) + (geo5^2))
        geo7 = GEO[i+2,1]
        geo8 = GEO[i+2,2]
        geo9 = sqrt((geo7^2) + (geo8^2))
        geo10 = (geo3+geo6+geo9)/2
        area = sqrt(geo10*(geo10-geo3)*(geo10-geo6)*(geo10-geo9))
        push!(b,area)
    end
    fullArea = (sum(b))
    return fullArea
end
#calculateAreaOfTriangle(GEO,cGrid)

#create vtk
function createVtk(VALin, grid, a, dh)
    hf = Set{Int64}()  # Verwenden Sie ein Set für effiziente Überprüfung und Hinzufügung
    dictVAL = Dict{Int, Float32}()
    center = 0

    # Kopieren von VALin auf die CPU
    VALin_host = Array(VALin)

    # Iterieren über die Zellen des Grids
    for i in 1:size(getcells(grid))[1]
        for j in 1:3
            center += 1
            node = getcells(grid, i).nodes[j]
            if !(node in hf)
                push!(hf, node)
                dictVAL[node] = VALin_host[center]
            end
        end
    end

    # Kopieren von `a[2][1]` auf die CPU
    a_host = Array(a[2][1])
    k = size(getnodes(grid))[1]
    u = fill(0.0, a_host[k] + 1)

    # Iterieren über die Knoten
    for i in 1:k
        u[a_host[i]] = dictVAL[i]
    end

    # Erstellen der VTK-Datei
    VTKGridFile("my-solutionn", dh)
end

#patchFIM  
function patchFIM(all_patches, PatchOneRing, d_all_patches, d_active_patchList, active_patchArray, d_active_patchArray, d_active_patchArray_includes_Neighbour, 
    d_GEO, d_VALin, d_VALout, d_NBH, d_soiV, d_soiVSum, d_VALinCopy, cellCount, d_Cv, d_C, amountOfTriangleinOnePatch, threadsPerBlock, blocksPerGrid, N, 
    sizeAllPatches, sizeActivePatchArray, sizeActivePatchArrayIncludesNeighbour, sizeActivePatchList, amountOfNeighbourPatchesinOnePatch, CH, CHv,d_rComp, lengthPatchOneRing,d_ModifiedPatchOneRingArray)

    while true
        #eventuell doch active patcharray mit aufnehmen und dann immer vergelcihen mit one ring 
        #ModifiedPatchOneRingArray = remove!(vec(reshape((permutedims(PatchOneRing)),length(PatchOneRing),1)),1, all_patches)
        ###### in eine funktion abkapseln und parallelliesieren
        # wenn ein patch in der active list war sodass am ende stück für stück modifiedOneRing leerer wird, damit man nicht jedes mal alten patch hat in der liste  
        h = sizeActivePatchList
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
        OneElemBoolArray = CUDA.fill(0,sizeActivePatchList)
        amountOfAddedNeighbours = CUDA.fill(0,1)
        #MainUpdate
        @cuda blocks = blocksPerGrid threads = threadsPerBlock MainUpdate(d_VALin,d_VALout,d_GEO,N,threadsPerBlock,d_active_patchArray,d_NBH,cellCount,d_Cv,amountOfTriangleinOnePatch,Int(blocksPerGrid/sizeActivePatchList),d_VALinCopy,d_soiV,d_soiVSum,d_rComp)
        synchronize()
        #findall(x->x!=1000.0,d_VALout)
        @cuda blocks = blocksPerGrid threads = threadsPerBlock MainUpdate2(d_VALin,d_VALout,d_GEO,N,threadsPerBlock,d_active_patchArray,d_NBH,cellCount,d_Cv,amountOfTriangleinOnePatch,Int(blocksPerGrid/sizeActivePatchList),d_VALinCopy,d_soiV,d_soiVSum)
        synchronize()

        
        #findall(x->x==0,d_Cv)
        #CvH Hilfsvariable für die Reduktion 
        CvH = CUDA.zeros(Int32,sizeActivePatchList,amountOfTriangleinOnePatch*3)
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
        
        @cuda blocks = blocksPerGrid_modify threads = threadsPerBlock_modify modify_PatchOneRing(d_ModifiedPatchOneRingArray, d_active_patchArray, amountOfTriangleinOnePatch, h, lengthPatchOneRing)
        synchronize()
        #ModifiedPatchOneRingArray = permutedims(reshape(d_ModifiedPatchOneRingArray,length(PatchOneRing[1,:]),size(PatchOneRing)[1]))
        # findall(x->x==1,d_Cv)
        # findall(x->x!=1000.0,d_VALin)
        #hier muss man schauen welche codestücke man noch Parallelisieren kann 
        #Check neighbour patches 
        cN = CheckNeighbour(d_VALin,d_GEO,d_NBH,d_Cv,d_C,cellCount,amountOfTriangleinOnePatch,d_all_patches,PatchOneRing,sizeAllPatches,sizeActivePatchArray,sizeActivePatchArrayIncludesNeighbour,amountOfNeighbourPatchesinOnePatch,d_active_patchArray,sizeActivePatchList,blocksPerGrid,d_active_patchArray_includes_Neighbour,d_VALinCopy, d_soiV,d_soiVSum,d_rComp, d_ModifiedPatchOneRingArray,OneElemBoolArray,amountOfAddedNeighbours,CvH,threadsPerBlock_Check,blocksPerGrid_Check)
        # findall(x->x==1,d_Cv)
        # findall(x->x!=1000.0,d_VALin)
        
        d_C = cN[1]
        d_Cv = cN[2]
        #d_l1 = cN[2]
        #re-initzialize variables 
        #active_patchList_includes_Neighbour = permutedims(reshape(permutedims(d_active_patchArray_includes_Neighbour),(amountOfTriangleinOnePatch,Int(size(d_active_patchArray_includes_Neighbour)[1]/amountOfTriangleinOnePatch))))
        
        #hier aufjedenfall draufschauen 
        uA = UpdateActiveList(d_all_patches,d_C,d_Cv,amountOfTriangleinOnePatch,sizeActivePatchList,d_active_patchArray, d_ModifiedPatchOneRingArray, d_active_patchArray_includes_Neighbour, sizeAllPatches, sizeActivePatchArray, sizeActivePatchArrayIncludesNeighbour, amountOfNeighbourPatchesinOnePatch, OneElemBoolArray,amountOfAddedNeighbours) 
        
        d_active_patchArray = uA
        if uA == 0
            break
        end
        sizeActivePatchList = Int(length(d_active_patchArray)/amountOfTriangleinOnePatch)
        d_C = CUDA.fill(Int32(1),sizeActivePatchList)
        d_Cv = CUDA.fill(Int32(0),sizeActivePatchList,amountOfTriangleinOnePatch*3)
        #d_Cv = cu(uA[3])
        #d_active_patchArray = cu(active_patchArray)
        #d_active_patchList = cu(active_patchList)
        active_patchArray_includes_Neighbour = d_active_patchArray
        d_active_patchArray_includes_Neighbour = vcat(active_patchArray_includes_Neighbour,zeros(Int,(length(all_patches)-length(active_patchArray_includes_Neighbour))))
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
      
        # CH = uA[1]
        # CHv = uA[3]
        # d_C = uA[5]
        # d_Cv = uA[6]
       
        sizeActivePatchArray = length(d_active_patchArray)
        sizeActivePatchArrayIncludesNeighbour = length(d_active_patchArray_includes_Neighbour)
        
        #findall(x->x!=0,cN[2])
        
    end
    return d_VALin    
end 

#Hauptausführungslogik 
function main()
    #Preprocessing

    #grid, hier festlegen wie fein das Gitter sein soll, je höher die Zahl desto feiner das Mesh 
    tri_grid = triangle_grid(5,5)
    grid = tri_grid[1]
    a = tri_grid[2]
    dh = tri_grid[3]

    # griderstelung scheint fehlerhaft zu sein, liegt an der Random Funktion bei fi 
    #unstructured grid
    # u_tri_grid = unstructured_triangle_grid(30,30,fi)
    # grid = u_tri_grid[1]
    # a = u_tri_grid[2]
    # dh = u_tri_grid[3]
    
    top = ExclusiveTopology(grid);
    #copy_Grid
    # c_u_tri_grid = copyGrid(30,30,grid)
    # cGrid = c_u_tri_grid[1]
    # c_a = c_u_tri_grid[2]
    # c_dh = c_u_tri_grid[3] 
    # #obtuse Angles fixen 
    # default_amountOfCells = length(getcells(grid))
    # k = 1
    # oT = getAllObtuseTriangles(k, grid)
    # if (length(oT) != 0)
    #     fixObtuseAngle2D(oT,grid,top)
    #     oT = getAllObtuseTriangles(default_amountOfCells+1,grid) 
    #     default_amountOfCells = length(getcells(grid))
    # end 
   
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

    #d_activeList = CuArray{Int}(0,1)
    #d_activeList = CUDA.fill(0,size(d_seedVertices)[1])
    #Dictionary of Init-Values
    #d_dictionary = CuArray{Float32}(0.0f0,size(getnodes(grid))[1])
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


    #define how many Patches/Partions you want 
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
    #all_patches = do_coloring(colors,colorsM)
    #active_patchList = Int8.(createActive_PatchList(seedVertices,colors,colorsM))
    active_patchList = Int64.(createActive_PatchList(seedVertices,partions,partionsM,grid,sizeOnePartion1))

    #Device variables activelist update scheme  
    d_all_patches = cu(all_patches)
    d_active_patchList = cu(active_patchList)
    active_patchArray = vec(reshape(permutedims(active_patchList),length(active_patchList),1))
    d_active_patchArray = cu(vec(reshape(permutedims(active_patchList),length(active_patchList),1)))
    active_patchArray_includes_Neighbour = vec(reshape(permutedims(active_patchList),length(active_patchList),1))
    for i in 1:(length(all_patches)-length(active_patchArray_includes_Neighbour))
        push!(active_patchArray_includes_Neighbour,0)
    end
    d_active_patchArray_includes_Neighbour = cu(active_patchArray_includes_Neighbour)

    #Sizes of Device variables activelist
    amountOfTriangleinOnePatch = length(all_patches[1,:])
    sizeAllPatches = Int(length(all_patches)/length(all_patches[1,:]))
    sizeActivePatchArray = length(active_patchArray)
    sizeActivePatchArrayIncludesNeighbour = length(active_patchArray_includes_Neighbour)
    sizeActivePatchList = size(active_patchList)[1]
    
    #One-Ring Datastructure 
    d_allTriangleNodesFromPatch_Array = CUDA.zeros(Int, sizeAllPatches,amountOfTriangleinOnePatch*3)
    if (amountOfTriangleinOnePatch > 256 && ((floor(Int,amountOfTriangleinOnePatch/256)+1) * sizeAllPatches) < 1024)  #hier die threadanzahl anpassen 
        threadsPerBlock = 256
        blocksPerGrid = (floor(Int,amountOfTriangleinOnePatch/256)+1) * sizeAllPatches
        additionalBlocksPerPatch = (floor(Int,amountOfTriangleinOnePatch/256)+1)
    elseif ((floor(Int,amountOfTriangleinOnePatch/256)+1) * sizeAllPatches) > 1024
        threadsPerBlock = 512
        blocksPerGrid = (floor(Int,amountOfTriangleinOnePatch/512)+1) * sizeAllPatches
        additionalBlocksPerPatch = (floor(Int,amountOfTriangleinOnePatch/512)+1)
    else
        threadsPerBlock = amountOfTriangleinOnePatch
        blocksPerGrid = sizeAllPatches
        additionalBlocksPerPatch = 1
    end 
    
    #PatchOneRing = create_PatchOneRing(all_patches,grid)
    PatchOneRing = parallel_create_PatchOneRing(blocksPerGrid, threadsPerBlock, d_all_patches, d_cells, d_allTriangleNodesFromPatch_Array, amountOfTriangleinOnePatch, sizeAllPatches, additionalBlocksPerPatch)
    d_ModifiedPatchOneRingArray = cu(vec(reshape((permutedims(PatchOneRing)),length(PatchOneRing),1))) 
    lengthPatchOneRing = length(PatchOneRing)
    amountOfNeighbourPatchesinOnePatch = length(PatchOneRing[1,:])
    
    #Cell-assembly data structure
    #GEO  
    GEO1 = zeros(Float64, size(getcells(grid))[1]*4, 2)
    d_GEO = cu(GEO1)
    if (amountOfCells > 256 && floor(Int,amountOfCells/256)+1 < 1024)  #hier die threadanzahl anpassen 
        threadsPerBlock = 256
        blocksPerGrid = floor(Int,amountOfCells/256)+1
    elseif floor(Int,amountOfCells/256)+1 > 1024
        threadsPerBlock = 512
        blocksPerGrid = floor(Int,amountOfCells/512)+1
    else
        threadsPerBlock = amountOfCells
        blocksPerGrid = 1
    end 
    @cuda blocks = blocksPerGrid threads = threadsPerBlock parallel_initializeGEO(f, d_GEO, d_cells, d_nodesA, amountOfCells)
    synchronize() 


    #GEO = initializeGEO(f,grid)   
    #VALin = initializeVAL(d_dictionary,grid)
    d_VAL_Array = CUDA.zeros(amountOfCells*3)
    @cuda blocks = blocksPerGrid threads = threadsPerBlock parallel_initializeVAL(d_dictionary,amountOfCells, d_cells, d_VAL_Array)
    synchronize()
    VALout = fill(1000.0f0, size(d_VAL_Array)[1])
    NBH = initializeNBH(grid,top)[1]
    soiV = initializeNBH(grid,top)[2]
    

    #Device variables Cell-assembly data structure
    #d_GEO = cu(GEO)
    d_VALin = d_VAL_Array
    d_VALout = cu(VALout)
    d_VALinCopy = CUDA.fill(0.0f0, size(d_VALin)[1])
    copyto!(d_VALinCopy,cu(d_VALin))
    cellCount = Int(((size(d_VALin)[1])/3))

    d_NBH = cu(NBH)
    d_soiV = cu(soiV)
    soiVSum = caluculateSoiVSum(soiV,grid)
    d_soiVSum = cu(soiVSum)
    #d_soiVSum_Array = CUDA.zeros(Int,amountOfCells)
    #reduction operator benutzen wegen zu hohen dingern timeout kommt 
    # @cuda blocks = blocksPerGrid threads = threadsPerBlock parallel_caluculateSoiVSum(d_soiV,d_soiVSum_Array,amountOfCells) 
    # synchronize()
    # d_soiVSum = d_soiVSum_Array
    

   
    #threads anzahl anpassen an anzahl der nodes maxthread anzahl 1024 per block 
    if(size(all_patches[1,:])[1] > 256 && ((ceil(Int,amountOfTriangleinOnePatch/threadsPerBlock) * size(active_patchList)[1]) < 1024))  #hier die threadanzahl anpassen 
        threadsPerBlock = 256
        #blocksPerGrid = ceil(Int,size(active_patchArray)[1]/threadsPerBlock)
        blocksPerGrid = ceil(Int,amountOfTriangleinOnePatch/threadsPerBlock) * size(active_patchList)[1]

    elseif  (ceil(Int,amountOfTriangleinOnePatch/threadsPerBlock) * size(active_patchList)[1]) > 1024
        threadsPerBlock = 512
        blocksPerGrid = ceil(Int,amountOfTriangleinOnePatch/threadsPerBlock) * size(active_patchList)[1]
    else
        threadsPerBlock = size(all_patches[1,:])[1]
        blocksPerGrid = Int64(size(active_patchArray)[1]/threadsPerBlock)
    end 
    
    N = threadsPerBlock * blocksPerGrid

    d_Cv = CUDA.zeros(Int32,sizeActivePatchList,amountOfTriangleinOnePatch*3)
    d_C = CUDA.fill(Int32(1),sizeActivePatchList)
    CHv = zeros(Int32,sizeActivePatchList,amountOfTriangleinOnePatch*3)
    CH = zeros(Int32,sizeActivePatchList)
    
    #zum Vergleich der beiden y-Werte aus den Nullstellen aus dem local solver
    rComp = fill(1000.0, size(d_VALin)[1], 4) #man muss dieses vergleichsarray mehrdimensional machen wegen lese zugriffen und read zugriffen etc 
    d_rComp = cu(rComp)
    #Hauptalgorithmus 
    VALin = patchFIM(all_patches, PatchOneRing,d_all_patches, d_active_patchList, active_patchArray, d_active_patchArray, d_active_patchArray_includes_Neighbour, 
    d_GEO, d_VALin, d_VALout, d_NBH, d_soiV, d_soiVSum, d_VALinCopy, cellCount, d_Cv, d_C, amountOfTriangleinOnePatch, threadsPerBlock, blocksPerGrid, N, 
    sizeAllPatches, sizeActivePatchArray, sizeActivePatchArrayIncludesNeighbour, sizeActivePatchList, amountOfNeighbourPatchesinOnePatch, CH, CHv, d_rComp,lengthPatchOneRing,d_ModifiedPatchOneRingArray)
    
    
    #Profiling through Nvidia Nsight Systems 
    # CUDA.@profile patchFIM(all_patches, PatchOneRing, VALin, 
    # d_all_patches, d_active_patchList, active_patchArray, d_active_patchArray, d_active_patchArray_includes_Neighbour, 
    # d_GEO, d_VALin, d_VALout, d_NBH, d_soiV, d_soiVSum, d_VALinCopy, cellCount, d_Cv, d_C, amountOfTriangleinOnePatch, threadsPerBlock, blocksPerGrid, N, 
    # sizeAllPatches, sizeActivePatchArray, sizeActivePatchArrayIncludesNeighbour, sizeActivePatchList, amountOfNeighbourPatchesinOnePatch, CH, CHv)

    #Output-Datei erstellen für das Mesh 
    createVtk(VALin, grid, a, dh)

    return findmax(d_VALin)
end 

main()

# 1. Optimierung: so viele Codblöcke im PatchFIm zu parallelliesieren wie nur geht 
# 702-708 parallelisiert zu modify_PatchOneRing(d_ModifiedPatchOneRingArray, d_active_patchArray, amountOfTriangleinOnePatch, h) 
# UpdateactiveList(...) teilweise parallelisiert zu UpdateActive_PatchArray(NonConvergence_Indices,sizeNonConvergence_Indices,d_active_patchArray, d_active_patchArray_includes_Neighbour, amountOfTriangleinOnePatch,N)

# 2. Optimierung: Algorithmus verändert
# UpdateactiveList fügt jetzt nicht mehr alle patches hinzu sondern nur noch die Nachbarn und entfernt konvergente Patches, immer wieder 
# konvergente Patches werden nicht mehr wieder hinzugefügt dank modify_PatchOneRing(...). Denn sobald ein patch in die aktive Liste geladen wird, 
# wird diese aus dem PatchOneRing entfernt 
# konvergenz wird dahingehend so geprüft, dass ein Dreieck schon mindestens zweimal das mainupdate durchlaufen haben muss, damit es eventuell konvergiert, um zu überprüfen
# ob das alte ergebnis gleich dem neuen ergebnis ist  

# 3. Optimierung: Preprocessing wichtige Funktionen zur Erstellung wichtiger Datenstrukturen z.B GEO, PatchOneRing
# Aktuelle Funktionen aus dem Preprocessing, die hinzugefügt wurden 
# --> gpu_initialization!(...), parallel_create_PatchOneRing(...), parallel_initializeGEO(...), parallel_initializeVAL(...)

# 4. Feinere meshes wie 200x200 oder 500x500 klappen nun auch, dort wird auch relativ schnell ein ergebnis ausgegeben.
# Für 1024x1024 reicht es allerdings noch nicht, da müssen wir bestimmte Kernels mehrmals ausführen 

# (Optimierung: GPU mehr auslasten)
# statt dass active_patchArray und active_patchList immer die patches hinzugefügt werden, 
# wird alles vor inisialisiert mit 0en und die dreiecke, die aktiv sind, die 0en aus liste und array werden ersetzt durch die indices der dreiecke -> so arbeiten mehr threads gleichzeitig
# das gleiche wurde auch zu C und Cv gemacht, und die leeren Nullen haben da auch gearbeitet 
# das ist sehr wichtig um updateactivelist zu optimieren, damit man da nur noch setzen muss statt hinzuzufügen und zu entfernen 

#geht doch nicht da wenn wir knoten und dreiecke im millionen bereich haben dann nicht alle gleichzeitig arbeiten können,
#deswegen lieber stück für stück hinzufügen und entfernen, updateactive list umbauen, habens so dass erst etwas in die aktive liste hinzugefügt wird wenn, patch convergiert
# also C vom patch 1 ist, dann wird hinzugefügt im update 

#++++++++++++++++++++++++++++++++++++++++++++++++++++++++++ Benchmarking ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
# Benchmarking des Preprocessings
function Preprocessing_Benchmarking()
    #Preprocessing

    #grid, hier festlegen wie fein das Gitter sein soll, je höher die Zahl desto feiner das Mesh 
    # tri_grid = triangle_grid(50,50)
    # grid = tri_grid[1]
    # a = tri_grid[2]
    # dh = tri_grid[3]

    #unstructured grid
    u_tri_grid = unstructured_triangle_grid(3,3,fi)
    grid = u_tri_grid[1]
    a = u_tri_grid[2]
    dh = u_tri_grid[3]
    
    top = ExclusiveTopology(grid);

    c_u_tri_grid = copyGrid(3,3,grid)
    cGrid = c_u_tri_grid[1]
    c_a = c_u_tri_grid[2]
    c_dh = c_u_tri_grid[3] 
    #obtuse Angles fixen 
    default_amountOfCells = length(getcells(grid))
    k = 1
    oT = getAllObtuseTriangles(k, grid)
    if (length(oT) != 0)
        fixObtuseAngle2D(oT,grid,top)
        oT = getAllObtuseTriangles(default_amountOfCells+1,grid) 
        default_amountOfCells = length(getcells(grid))
    end 
   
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

    #d_activeList = CuArray{Int}(0,1)
    d_activeList = CUDA.fill(0,size(d_seedVertices)[1])
    #Dictionary of Init-Values
    #d_dictionary = CuArray{Float32}(0.0f0,size(getnodes(grid))[1])
    d_dictionary = CUDA.fill(0.0f0, size(getnodes(grid))[1])

    #Kernel 1
    #Dictionary wird initalisiert anhand der seedVertices
    blocksPerGrid = 5
    @cuda threads=Int64(round(size(d_asd)[1]/blocksPerGrid)) blocks=blocksPerGrid gpu_initialization!(d_asd,d_seedVertices,d_activeList,d_dictionary)
    synchronize()


    #define how many Patches/Partions you want 
    partions = sort(gridPartioning(4,:RECURSIVE,grid))
    sizeOnePartion = max(size(partions[1])[1],size(partions[2])[1],size(partions[3])[1],size(partions[4])[1])
    partionsM = zeros(Int64, size(partions)[1], sizeOnePartion)
    # colors = sort(Ferrite.create_coloring(grid))
    # colorsM = zeros(Int8, size(colors)[1], size(colors[1])[1])

    #Erzeugt Input-Data für patchFim 
    all_patches = convertPartionsintoMatrix(partions,partionsM,dh)
    #all_patches = do_coloring(colors,colorsM)
    #active_patchList = Int8.(createActive_PatchList(seedVertices,colors,colorsM))
    active_patchList = Int64.(createActive_PatchList(seedVertices,partions,partionsM,grid,sizeOnePartion))

    
    PatchOneRing = create_PatchOneRing(all_patches,grid)
    
    #Cell-assembly data structure  
    GEO = initializeGEO(f,grid)
    VALin = initializeVAL(d_dictionary,grid)
    VALout = fill(1000.0f0, size(VALin)[1])
    NBH = initializeNBH(grid,top)[1]
    soiV = initializeNBH(grid,top)[2]
    soiVSum = caluculateSoiVSum(soiV,grid)

    #Device variables 
    d_all_patches = cu(all_patches)
    d_active_patchList = cu(active_patchList)
    active_patchArray = vec(reshape(permutedims(active_patchList),length(active_patchList),1))
    d_active_patchArray = cu(vec(reshape(permutedims(active_patchList),length(active_patchList),1)))
    active_patchArray_includes_Neighbour = vec(reshape(permutedims(active_patchList),length(active_patchList),1))
    for i in 1:(length(all_patches)-length(active_patchArray_includes_Neighbour))
        push!(active_patchArray_includes_Neighbour,0)
    end
    d_active_patchArray_includes_Neighbour = cu(active_patchArray_includes_Neighbour)

    d_GEO = cu(GEO)
    d_VALin = cu(VALin)
    d_VALout = cu(VALout)
    d_NBH = cu(NBH)
    d_soiV = cu(soiV)
    d_soiVSum = cu(soiVSum)
    d_VALinCopy = CUDA.fill(0.0f0, size(VALin)[1])
    copyto!(d_VALinCopy,cu(VALin))
    
    cellCount = Int(((size(VALin)[1])/3))
    d_Cv = CUDA.zeros(Int,size(active_patchList)[1],size(active_patchList[1,:])[1]*3)
    d_C = CUDA.fill(1,size(active_patchList)[1])
    
    amountOfTriangleinOnePatch = Int(size(d_Cv[1,:])[1]/3)
    #threads anzahl anpassen an anzahl der nodes maxthread anzahl 1024 per block 
    if(size(all_patches[1,:])[1] > 256)  #hier die threadanzahl anpassen 
        threadsPerBlock = 256
        #blocksPerGrid = ceil(Int,size(active_patchArray)[1]/threadsPerBlock)
        blocksPerGrid = ceil(Int,amountOfTriangleinOnePatch/threadsPerBlock) * size(active_patchList)[1]
    else
        threadsPerBlock = size(all_patches[1,:])[1]
        blocksPerGrid = Int64(size(active_patchArray)[1]/threadsPerBlock)
    end 
    
    N = threadsPerBlock * blocksPerGrid

    sizeAllPatches = Int(length(all_patches)/length(all_patches[1,:]))
    sizeActivePatchArray = length(active_patchArray)
    sizeActivePatchArrayIncludesNeighbour = length(active_patchArray_includes_Neighbour)
    sizeActivePatchList = size(active_patchList)[1]
    amountOfNeighbourPatchesinOnePatch = length(PatchOneRing[1,:])
    
    CH = zeros(Int,sizeAllPatches)
    CHv = zeros(Int,sizeAllPatches,amountOfTriangleinOnePatch*3)
end 

function mainupdate_benchmark(d_VALin,d_VALout,d_GEO,N,threadsPerBlock,d_active_patchArray,d_NBH,cellCount,d_Cv,amountOfTriangleinOnePatch,blocksPerGrid,sizeActivePatchList,d_VALinCopy,d_soiV,d_soiVSum)
    CUDA.@sync begin 
        @cuda blocks = blocksPerGrid threads = threadsPerBlock MainUpdate(d_VALin,d_VALout,d_GEO,N,threadsPerBlock,d_active_patchArray,d_NBH,cellCount,d_Cv,amountOfTriangleinOnePatch,Int(blocksPerGrid/sizeActivePatchList),d_VALinCopy,d_soiV,d_soiVSum)
    end 
    #synchronize()
    
    CUDA.@sync begin
        @cuda blocks = blocksPerGrid threads = threadsPerBlock MainUpdate2(d_VALin,d_VALout,d_GEO,N,threadsPerBlock,d_active_patchArray,d_NBH,cellCount,d_Cv,amountOfTriangleinOnePatch,Int(blocksPerGrid/sizeActivePatchList),d_VALinCopy,d_soiV,d_soiVSum)
    end
    #synchronize()

    CUDA.@sync begin
        @cuda blocks = blocksPerGrid threads = threadsPerBlock MainUpdate3(d_VALin,d_VALout,d_GEO,N,threadsPerBlock,d_active_patchArray,d_NBH,cellCount,d_Cv,amountOfTriangleinOnePatch,Int(blocksPerGrid/sizeActivePatchList),d_VALinCopy,d_soiV,d_soiVSum)
    end
    synchronize()
end

function CheckNeighbour_benchmark(VALin,GEO,NBH,Cv,C,cellCount,amountOfTriangleinOnePatch,all_patches,active_patchList,PatchOneRing,sizeAllPatches,sizeActivePatchArray,sizeActivePatchArrayIncludesNeighbour,amountOfNeighbourPatchesinOnePatch,active_patchArray,sizeActivePatchList,blocksPerGrid,active_patchArray_includes_Neighbour,VALinCopy,soiV,soiVSum)
    #hier noch die elemente entfernen 
    ###### in eine funktion abkapseln 
    
    ModifiedPatchOneRingArray=PatchOneRing
    for i in active_patchArray[1:amountOfTriangleinOnePatch:end]
        temp = remove!(vec(reshape((permutedims(ModifiedPatchOneRingArray)),length(ModifiedPatchOneRingArray),1)),i, all_patches)
        ModifiedPatchOneRingArray = permutedims(reshape(temp,length(PatchOneRing[1,:]),size(PatchOneRing)[1]))
    end
    ModifiedPatchOneRingArray=vec(reshape((permutedims(ModifiedPatchOneRingArray)),length(ModifiedPatchOneRingArray),1))
    d_ModifiedPatchOneRingArray = cu(ModifiedPatchOneRingArray)
    OneElemBoolArray = CUDA.fill(0,sizeActivePatchList)
    amountOfAddedNeighbours = CUDA.fill(0,1)
    
    #CvH Hilfsvariable für die Reduktion 
    CvH = CUDA.zeros(Int,sizeActivePatchList,amountOfTriangleinOnePatch*3)
    copyto!(CvH,Cv)
   
    
    if(size(all_patches[1,:])[1] > 256)
        threadsPerBlock = 256
        blocksPerGrid = ceil(Int,(cld(length(CvH[1,:]),2))/256) * size(CvH)[1] 
    else
        threadsPerBlock = cld(length(Cv[1,:]),2)    
    end 
    #Reduction 
    #@cuda threads=threadsPerBlock blocks=blocksPerGrid reduce_block(&,CvH,C, amountOfTriangleinOnePatch*3)
    #hier ist noch ein Fehler!!!!!!!!!!
    #@cuda threads=2 blocks=8 reduce_grid_atomic(&, a, b,4,size(a[1,:])[1])
    
    CUDA.@sync begin 
        @cuda threads=threadsPerBlock blocks=blocksPerGrid reduce_grid_atomic(&,CvH,C,Int(blocksPerGrid/size(C)[1]),amountOfTriangleinOnePatch*3)
        #synchronize()
    end 
   
    
    CUDA.@sync begin
        #add neigbour to L
        @cuda threads=sizeActivePatchList addNeighbourToActiveList(C,active_patchList,all_patches,d_ModifiedPatchOneRingArray,active_patchArray_includes_Neighbour,sizeAllPatches,sizeActivePatchArray,amountOfTriangleinOnePatch,sizeActivePatchArrayIncludesNeighbour,amountOfNeighbourPatchesinOnePatch,OneElemBoolArray,amountOfAddedNeighbours)
        #synchronize()
    end
    
    # if C[1] == 1
    #     return 1,active_patchArray_includes_Neighbour
    # end

    #re-initzialize 
    VALout = CUDA.fill(1000.0f0, size(VALin)[1])
    Cv1 = zeros(Int,sizeActivePatchList,amountOfTriangleinOnePatch*3)
    copyto!(Cv1,Cv)
    global d_Cv = cu(vcat(Cv1,zeros(Int,amountOfAddedNeighbours[1],amountOfTriangleinOnePatch*3)))
    #C1 = zeros(Int,sizeActivePatchList)
    #copyto!(C1,C)
    #global d_C = cu(vcat(C1,zeros(Int,amountOfAddedNeighbours[1])))
    global d_C = CUDA.fill(1,sizeActivePatchList+amountOfAddedNeighbours[1])
   
   
    if(size(all_patches[1,:])[1] > 256)
        threadsPerBlock = 256
        blocksPerGrid = ceil(Int,amountOfTriangleinOnePatch/threadsPerBlock) * size(active_patchList)[1] + (ceil(Int,size(active_patchList[1,:])[1]/threadsPerBlock)*amountOfAddedNeighbours[1]) 
    else
        threadsPerBlock = size(all_patches[1,:])[1]
        blocksPerGrid = Int64(size(active_patchArray)[1]/threadsPerBlock) + amountOfAddedNeighbours[1]    
    end 
    N = threadsPerBlock * blocksPerGrid
    #do MainUpdate again with including neighbour patches 
    # @cuda blocks = blocksPerGrid threads = threadsPerBlock MainUpdate(VALin,VALout,GEO,N,threadsPerBlock,active_patchArray_includes_Neighbour,NBH,cellCount,d_Cv,amountOfTriangleinOnePatch,Int(blocksPerGrid/size(d_Cv)[1]),VALinCopy)
    # synchronize()
    CUDA.@sync begin
        @cuda blocks = blocksPerGrid threads = threadsPerBlock MainUpdate(VALin,VALout,GEO,N,threadsPerBlock,active_patchArray_includes_Neighbour,NBH,cellCount,d_Cv,amountOfTriangleinOnePatch,Int(blocksPerGrid/size(d_Cv)[1]),VALinCopy,soiV,soiVSum)
    end
    #synchronize()
    CUDA.@sync begin
        @cuda blocks = blocksPerGrid threads = threadsPerBlock MainUpdate2(VALin,VALout,GEO,N,threadsPerBlock,active_patchArray_includes_Neighbour,NBH,cellCount,d_Cv,amountOfTriangleinOnePatch,Int(blocksPerGrid/size(d_Cv)[1]),VALinCopy,soiV,soiVSum)
    end
    #synchronize()
    CUDA.@sync begin
        @cuda blocks = blocksPerGrid threads = threadsPerBlock MainUpdate3(VALin,VALout,GEO,N,threadsPerBlock,active_patchArray_includes_Neighbour,NBH,cellCount,d_Cv,amountOfTriangleinOnePatch,Int(blocksPerGrid/size(d_Cv)[1]),VALinCopy,soiV,soiVSum)
    end
    copyto!(VALin,VALinCopy)
    #synchronize()
    
    #Reduction 
    #@cuda threads=cld(length(d_Cv[1,:]),2) blocks=blocksPerGrid reduce_block(&,d_Cv,d_C, amountOfTriangleinOnePatch*3)
    if(size(all_patches[1,:])[1] > 256)
        threadsPerBlock = 256
        blocksPerGrid = ceil(Int,(cld(length(d_Cv[1,:]),2))/256) * size(d_Cv)[1]
    else
        threadsPerBlock = cld(length(d_Cv[1,:]),2)    
    end 
    CUDA.@sync begin
        C2 = zeros(Int,size(d_Cv)[1],amountOfTriangleinOnePatch*3)
        copyto!(C2,d_Cv)
    end
  
    CUDA.@sync begin
        #@cuda threads=threadsPerBlock blocks=blocksPerGrid reduce_grid_atomic(&,d_Cv,d_C,amountOfTriangleinOnePatch*3)
        @cuda threads=threadsPerBlock blocks=blocksPerGrid reduce_grid_atomic(&,cu(C2),d_C,Int(blocksPerGrid/size(C2)[1]),amountOfTriangleinOnePatch*3)
       #synchronize()
    end

    return d_C, d_Cv
end

function patchFIM_benchmark(all_patches, PatchOneRing, d_all_patches, d_active_patchList, active_patchArray, d_active_patchArray, d_active_patchArray_includes_Neighbour, 
    d_GEO, d_VALin, d_VALout, d_NBH, d_soiV, d_soiVSum, d_VALinCopy, cellCount, d_Cv, d_C, amountOfTriangleinOnePatch, threadsPerBlock, blocksPerGrid, N, 
    sizeAllPatches, sizeActivePatchArray, sizeActivePatchArrayIncludesNeighbour, sizeActivePatchList, amountOfNeighbourPatchesinOnePatch, CH, CHv)

    MainUp = Array{Float64,1}()
    CheckN = Array{Float64,1}()
    UpdateA = Array{Float64,1}()
    while true
        t1 = CUDA.@timed mainupdate_benchmark(d_VALin,d_VALout,d_GEO,N,threadsPerBlock,d_active_patchArray,d_NBH,cellCount,d_Cv,amountOfTriangleinOnePatch,blocksPerGrid,sizeActivePatchList,d_VALinCopy,d_soiV,d_soiVSum)
        push!(MainUp,t1[2])
        #synchronize()
        copyto!(d_VALin,d_VALinCopy);
       
        #hier muss man schauen welche codestücke man noch Parallelisieren kann 
        #Check neighbour patches 
        t2 = CUDA.@timed cN = CheckNeighbour_benchmark(d_VALin,d_GEO,d_NBH,d_Cv,d_C,cellCount,amountOfTriangleinOnePatch,d_all_patches,d_active_patchList,PatchOneRing,sizeAllPatches,sizeActivePatchArray,sizeActivePatchArrayIncludesNeighbour,amountOfNeighbourPatchesinOnePatch,d_active_patchArray,sizeActivePatchList,blocksPerGrid,d_active_patchArray_includes_Neighbour,d_VALinCopy, d_soiV,d_soiVSum)
        push!(CheckN,t2[2])

        d_C = cN[1]
        d_Cv = cN[2]
        #re-initzialize variables 
        active_patchList_includes_Neighbour = permutedims(reshape(permutedims(d_active_patchArray_includes_Neighbour),(amountOfTriangleinOnePatch,Int(size(d_active_patchArray_includes_Neighbour)[1]/amountOfTriangleinOnePatch))))
        
        t3 = @timed uA = UpdateActiveList(active_patchArray,active_patchList_includes_Neighbour,all_patches,d_C,amountOfTriangleinOnePatch,sizeAllPatches,d_Cv,CH,CHv) # hier ist ein bottleneck, lösung wäre Parallelisieren
        push!(UpdateA,t3[2])

        active_patchArray = uA[2]
        active_patchList = uA[4]
        if isempty(active_patchArray)
            break
        end
        d_active_patchArray = cu(active_patchArray)
        d_active_patchList = cu(uA[4])
        active_patchArray_includes_Neighbour = vec(reshape(permutedims(d_active_patchList),length(d_active_patchList),1))
        for i in 1:(length(all_patches)-length(active_patchArray_includes_Neighbour))
            push!(active_patchArray_includes_Neighbour,0)
        end
        d_active_patchArray_includes_Neighbour = cu(active_patchArray_includes_Neighbour)
        VALout = fill(1000.0f0, size(VALin)[1])
        d_VALout = cu(VALout)

        #threads anzahl anpassen an anzahl der nodes maxthread anzahl 1024 per block 
        if(size(all_patches[1,:])[1] > 256)
            threadsPerBlock = 256
            #blocksPerGrid = ceil(Int,size(active_patchArray)[1]/threadsPerBlock)
            blocksPerGrid = ceil(Int,amountOfTriangleinOnePatch/threadsPerBlock) * size(active_patchList)[1]
        else
            threadsPerBlock = size(all_patches[1,:])[1]
            blocksPerGrid = Int64(size(active_patchArray)[1]/threadsPerBlock)
        end 
        N = threadsPerBlock * blocksPerGrid
      
        CH = uA[1]
        CHv = uA[3]
        d_C = uA[5]
        d_Cv = uA[6]
       
        sizeActivePatchArray = length(active_patchArray)
        sizeActivePatchArrayIncludesNeighbour = length(active_patchArray_includes_Neighbour)
        sizeActivePatchList = size(uA[4])[1]
        
        
    end
    return d_VALin, MainUp, CheckN, UpdateA
end 

function main_benchmark()
    #Preprocessing

    #grid, hier festlegen wie fein das Gitter sein soll, je höher die Zahl desto feiner das Mesh 
    # tri_grid = triangle_grid(50,50)
    # grid = tri_grid[1]
    # a = tri_grid[2]
    # dh = tri_grid[3]

    #unstructured grid
    u_tri_grid = unstructured_triangle_grid(20,20,fi)
    grid = u_tri_grid[1]
    a = u_tri_grid[2]
    dh = u_tri_grid[3]
    
    top = ExclusiveTopology(grid);

    c_u_tri_grid = copyGrid(20,20,grid)
    cGrid = c_u_tri_grid[1]
    c_a = c_u_tri_grid[2]
    c_dh = c_u_tri_grid[3] 
    #obtuse Angles fixen 
    default_amountOfCells = length(getcells(grid))
    k = 1
    oT = getAllObtuseTriangles(k, grid)
    if (length(oT) != 0)
        fixObtuseAngle2D(oT,grid,top)
        oT = getAllObtuseTriangles(default_amountOfCells+1,grid) 
        default_amountOfCells = length(getcells(grid))
    end 
   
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

    #d_activeList = CuArray{Int}(0,1)
    d_activeList = CUDA.fill(0,size(d_seedVertices)[1])
    #Dictionary of Init-Values
    #d_dictionary = CuArray{Float32}(0.0f0,size(getnodes(grid))[1])
    d_dictionary = CUDA.fill(0.0f0, size(getnodes(grid))[1])

    #Kernel 1
    #Dictionary wird initalisiert anhand der seedVertices
    blocksPerGrid = 20
    @cuda threads=Int64(round(size(d_asd)[1]/blocksPerGrid)) blocks=blocksPerGrid gpu_initialization!(d_asd,d_seedVertices,d_activeList,d_dictionary)
    synchronize()


    #define how many Patches/Partions you want 
    partions = sort(gridPartioning(4,:RECURSIVE,grid))
    sizeOnePartion = max(size(partions[1])[1],size(partions[2])[1],size(partions[3])[1],size(partions[4])[1])
    partionsM = zeros(Int64, size(partions)[1], sizeOnePartion)
    # colors = sort(Ferrite.create_coloring(grid))
    # colorsM = zeros(Int8, size(colors)[1], size(colors[1])[1])

    #Erzeugt Input-Data für patchFim 
    all_patches = convertPartionsintoMatrix(partions,partionsM,dh)
    #all_patches = do_coloring(colors,colorsM)
    #active_patchList = Int8.(createActive_PatchList(seedVertices,colors,colorsM))
    active_patchList = Int64.(createActive_PatchList(seedVertices,partions,partionsM,grid,sizeOnePartion))

    
    PatchOneRing = create_PatchOneRing(all_patches,grid)
    
    #Cell-assembly data structure  
    GEO = initializeGEO(f,grid)
    VALin = initializeVAL(d_dictionary,grid)
    VALout = fill(1000.0f0, size(VALin)[1])
    NBH = initializeNBH(grid,top)[1]
    soiV = initializeNBH(grid,top)[2]
    soiVSum = caluculateSoiVSum(soiV,grid)

    #Device variables 
    d_all_patches = cu(all_patches)
    d_active_patchList = cu(active_patchList)
    active_patchArray = vec(reshape(permutedims(active_patchList),length(active_patchList),1))
    d_active_patchArray = cu(vec(reshape(permutedims(active_patchList),length(active_patchList),1)))
    active_patchArray_includes_Neighbour = vec(reshape(permutedims(active_patchList),length(active_patchList),1))
    for i in 1:(length(all_patches)-length(active_patchArray_includes_Neighbour))
        push!(active_patchArray_includes_Neighbour,0)
    end
    d_active_patchArray_includes_Neighbour = cu(active_patchArray_includes_Neighbour)

    d_GEO = cu(GEO)
    d_VALin = cu(VALin)
    d_VALout = cu(VALout)
    d_NBH = cu(NBH)
    d_soiV = cu(soiV)
    d_soiVSum = cu(soiVSum)
    d_VALinCopy = CUDA.fill(0.0f0, size(VALin)[1])
    copyto!(d_VALinCopy,cu(VALin))
    
    cellCount = Int(((size(VALin)[1])/3))
    d_Cv = CUDA.zeros(Int,size(active_patchList)[1],size(active_patchList[1,:])[1]*3)
    d_C = CUDA.fill(1,size(active_patchList)[1])
    
    amountOfTriangleinOnePatch = Int(size(d_Cv[1,:])[1]/3)
    #threads anzahl anpassen an anzahl der nodes maxthread anzahl 1024 per block 
    if(size(all_patches[1,:])[1] > 256)  #hier die threadanzahl anpassen 
        threadsPerBlock = 256
        #blocksPerGrid = ceil(Int,size(active_patchArray)[1]/threadsPerBlock)
        blocksPerGrid = ceil(Int,amountOfTriangleinOnePatch/threadsPerBlock) * size(active_patchList)[1]
    else
        threadsPerBlock = size(all_patches[1,:])[1]
        blocksPerGrid = Int64(size(active_patchArray)[1]/threadsPerBlock)
    end 
    
    N = threadsPerBlock * blocksPerGrid

    sizeAllPatches = Int(length(all_patches)/length(all_patches[1,:]))
    sizeActivePatchArray = length(active_patchArray)
    sizeActivePatchArrayIncludesNeighbour = length(active_patchArray_includes_Neighbour)
    sizeActivePatchList = size(active_patchList)[1]
    amountOfNeighbourPatchesinOnePatch = length(PatchOneRing[1,:])
    
    CH = zeros(Int,sizeAllPatches)
    CHv = zeros(Int,sizeAllPatches,amountOfTriangleinOnePatch*3)

    #Hauptalgorithmus 
    results = patchFIM_benchmark(all_patches, PatchOneRing, d_all_patches, d_active_patchList, active_patchArray, d_active_patchArray, d_active_patchArray_includes_Neighbour, 
    d_GEO, d_VALin, d_VALout, d_NBH, d_soiV, d_soiVSum, d_VALinCopy, cellCount, d_Cv, d_C, amountOfTriangleinOnePatch, threadsPerBlock, blocksPerGrid, N, 
    sizeAllPatches, sizeActivePatchArray, sizeActivePatchArrayIncludesNeighbour, sizeActivePatchList, amountOfNeighbourPatchesinOnePatch, CH, CHv);
    
    
    #Profiling through Nvidia Nsight Systems 
    # CUDA.@profile patchFIM(all_patches, PatchOneRing, VALin, 
    # d_all_patches, d_active_patchList, active_patchArray, d_active_patchArray, d_active_patchArray_includes_Neighbour, 
    # d_GEO, d_VALin, d_VALout, d_NBH, d_soiV, d_soiVSum, d_VALinCopy, cellCount, d_Cv, d_C, amountOfTriangleinOnePatch, threadsPerBlock, blocksPerGrid, N, 
    # sizeAllPatches, sizeActivePatchArray, sizeActivePatchArrayIncludesNeighbour, sizeActivePatchList, amountOfNeighbourPatchesinOnePatch, CH, CHv)

    #Output-Datei erstellen für das Mesh 
    #createVtk(VALin, cGrid, c_a, c_dh)
    return results
end 

# 1. Benchmarking Preprocessing 
# io = IOContext(stdout, :histmin=>5000000, :histmax=>50000000, :logbins=>true)
# b = @benchmark Preprocessing_Benchmark() gctrial=true seconds=5;
# show(io, MIME("text/plain"), b)

#2. Benchmarking main()
# io = IOContext(stdout, :histmin=>30000000, :histmax=>80000000, :logbins=>true)
# b = @benchmark main() gctrial=true seconds=5;
# show(io, MIME("text/plain"), b)

#3. Benchmarking patchFIM: Important functions
results = main_benchmark()
VALin = results[1]
MainUp = results[2]
CheckN = results[3]
UpdateA = results[4]
TotalTimeMainUp = sum(MainUp)
TotaltimeCheckN = sum(CheckN)
TotaltimeUpdate = sum(UpdateA)

#Plotten der results
#X: Anzahl Ausführungen, Y: Zeit pro Ausführung
#Plot 1: Mainup
a = scatter([MainUp,CheckN,UpdateA],label="")

plot!([MainUp], title="Benchmarking results: PatchFIM", label= "MainUp", marker = "o",markersize= 4, legendfont=font(7))
scatter!([0],[0], label=" ", ms=0, mc=:white, msc=:white)
plot!([CheckN], title="Benchmarking results: PatchFIM", label= "CheckN", marker = "o",markersize= 4, legendfont=font(7))
scatter!([0],[0], label=" ", ms=0, mc=:white, msc=:white)
plot!([UpdateA], title="Benchmarking results: PatchFIM", label= "UpdateA", marker = "o",markersize= 4, legendfont=font(7))


xlabel!("Execution")
ylabel!("Time/Execution")
