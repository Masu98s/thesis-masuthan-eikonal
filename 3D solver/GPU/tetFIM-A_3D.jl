# four Arrays are needed, GEO, VAL, OFFSETS and GATHER
# GEO stores "compacted" geometry and speed Information separately
# GEO is divided in subsegments with a predefined size that is determined by the largest agglomeration 
# VAL stores per-tetrahedron values of the solution 
# GATHER array stores concatenated per-vertex gather-lists which are the indices to VAL for the per-vertex solution, ist wie unser modifiziertes NBH, dass auch im 2D beschreiben
# NBH: alte vs neue Datenstruktur  
# OFFSETS array indicates the starting and ending of the gather-list of each node in the GATHER array, ist wie soiV und soiVSum
# In graph theory, the valency of a vertex is sometimes used to mean its degree, i.e. the number of edges incident on it. paper nachschlagen dazu 
# Each thread of a block is responsible for updating all four vertex values of a tetrahedron, and the intermediate results are stored in the VAL array
# Then we need to find the final value of a node, which is the minimum of its potential values which are stored in the per-tetrahedron VAL array

#einfach wie cu_patchFIM implementieren nur für tetraeder wegen GEO müssen wir schauen und probieren 



using Ferrite,CUDA, Test
using ForwardDiff
using Roots
using RootSolvers
#using Plots
using FerriteGmsh
using BenchmarkTools
using IntervalArithmetic, IntervalRootFinding
using Metis 

#Dictionary wird anhand der Seedvertices mit 1000ern initalisiert 
function gpu_initialization!_3D(v,b,d)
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

function create_partitioning(grid::Grid{dim,C,T}, grid_topology::ExclusiveTopology, n_partitions, partition_alg) where {dim,C,T}
    N = getncells(grid)
    @assert N > 0
    
    if n_partitions == 1
        return ones(N)
    end

    # Set up the element connectivity graph
    xadj = Vector{Metis.idx_t}(undef, N+1)
    xadj[1] = 1
    adjncy = Vector{Metis.idx_t}(undef, 0)
    @inbounds for i in 1:N
        n_neighbors = 0
        for neighbor ∈ getneighborhood(grid_topology, grid, CellIndex(i))
            push!(adjncy, neighbor)
            n_neighbors += 1
        end
        xadj[i+1] = xadj[i] + n_neighbors
    end

    # Generate a partitioning
    return Metis.partition(
        Metis.Graph(
            Metis.idx_t(N),
            xadj,
            adjncy
        ),
        n_partitions;
        alg=partition_alg
    )
end 
#Grid wird partioniert 
function gridPartioning(n_partitions,partition_alg,grid)
    parts = create_partitioning(grid,ExclusiveTopology(grid),n_partitions,partition_alg)
    a = Array{Array{Int64,1},1}()

    for i in 1:n_partitions 
        push!(a,findall(x->x == i,Vector{Int64}(parts)))
    end

    return a
end 

function convertPartionsintoMatrix(partions,partionsM,dh)
    vtk_grid("my-solutionn", dh) do vtk
        Ferrite.vtk_cell_data_colors(vtk,partions)
    end 
    for i in 1:(size(partions)[1])
        for j in 1:(size(partions[i])[1])
            partionsM[i,j] += partions[i][j]
        end
    end
    return partionsM 
end

#Node
struct Node_
    x
    y
    z
end

#Edge
mutable struct Edge
    nodes::NTuple{2,Node_}
end
#Umloegende Edge-Winkel der jeweiligen Knoten 
mutable struct Angles
    vertex::Int64
    angles::NTuple{3,Float64}
end
#Tetrahedron
struct Tetrahedron_
    nodes::NTuple{4,Int64}
    edges::NTuple{6,Edge}
    anglesPerVertex::NTuple{4,Angles}
end

#calculate Angle
function angle(a, b)
    if(a.nodes[1] != b.nodes[1] && a.nodes[2] != b.nodes[2])
        posX1 = (a.nodes[1].x - a.nodes[2].x)
        posY1 = (a.nodes[1].y - a.nodes[2].y)
        posZ1 = (a.nodes[1].z - a.nodes[2].z)
        vec1 = [posX1, posY1, posZ1]
        posX2 = (b.nodes[2].x - b.nodes[1].x)
        posY2 = (b.nodes[2].y - b.nodes[1].y)
        posZ2 = (b.nodes[2].z - b.nodes[1].z)
        vec2 = [posX2, posY2, posZ2]
    else 
        posX1 = (a.nodes[2].x - a.nodes[1].x)
        posY1 = (a.nodes[2].y - a.nodes[1].y)
        posZ1 = (a.nodes[2].z - a.nodes[1].z)
        vec1 = [posX1, posY1, posZ1]
        posX2 = (b.nodes[2].x - b.nodes[1].x)
        posY2 = (b.nodes[2].y - b.nodes[1].y)
        posZ2 = (b.nodes[2].z - b.nodes[1].z)
        vec2 = [posX2, posY2, posZ2]
    end
   
    
    return acosd(clamp(vec1⋅vec2/(norm(vec1)*norm(vec2)), -1, 1)) 
end

#get Tetrahedra Information
function Tetrahedron_(i::Int,grid)
    kells = Array{Tuple{Node{3,Float64},Node{3,Float64}}, 1}() 
    d = Dict{Int, Array{Edge}}()
    
    #edges = [Set{Tuple{Node{2,Float64},Node{2,Float64}}}() for k=1:1, j=1:4]
    
        anglesPerVertex = Array{Angles, 1}()
        edg = Array{Edge,1}()
        nod = Array{Int,1}()
      
        for k in 1:3
    
            e = grid.cells[i].nodes[k]
        
            for s in 1:4-k
                c = k+s
                if(c >= 5) 
                    c = c%4
                end
                e1 = grid.cells[i].nodes[c]
                nodesidcx = getnodes(grid, e);
                nodesidcx1 = getnodes(grid,e1);
                t1 = Node_(nodesidcx.x[1], nodesidcx.x[2], nodesidcx.x[3])
                t2 = Node_(nodesidcx1.x[1], nodesidcx1.x[2], nodesidcx1.x[3])
                nd = Edge((t1,t2))
                push!(edg, nd)
                
            end
            push!(nod,e)
            
        
        end
        push!(nod, grid.cells[i].nodes[4])
        for v in 1:4
            node = getnodes(grid, nod[v])
            ang = Array{Float64,1}()
            active_edg = Array{Edge,1}()
            for e in 1:6
                if(Node_(node.x[1],node.x[2],node.x[3]) in edg[e].nodes)
                    push!(active_edg, edg[e])
                end
            end 
            a1 = angle(active_edg[2],active_edg[1])
            a2 = angle(active_edg[3],active_edg[1])
            a3 = angle(active_edg[2],active_edg[3])
            angles = Angles(nod[v],(a1,a2,a3))
            push!(anglesPerVertex,angles)
        end 
    
        #alle drei Winkeln an den Knoten anschauen zwischen den Edges 
        #edg[1] geht von 1 nach 2
        #edge[2] geht von 2 nach 3
        #edg[3] geht von 1 nach 3
        #angle(1,3) ist v1 
        #angle(1,2) ist v2 
        #angle(2,3) ist v3 
        return Tetrahedron_((nod[1],nod[2],nod[3],nod[4]),(edg[1],edg[2],edg[3],edg[4],edg[5],edg[6]),(anglesPerVertex[1], anglesPerVertex[2], anglesPerVertex[3], anglesPerVertex[4]))
        #push!(d, i => edg)
        #show(edg)
    
end

#Active_PatchList wird initalisiert anhand der Seedvertices
function createActive_PatchList(seedVertices,colors,colorsM,grid,sizeOnePartion)
    activeList_PatchM = reshape([],0,sizeOnePartion)
    for k in 1:(size(getcells(grid))[1])
        for i in 1:(size(seedVertices)[1])
            if(seedVertices[i] in Tetrahedron_(k,grid).nodes)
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
            if(seedVertices[i] in Tetrahedron_(k,grid).nodes)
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


function parallel_mergeAllTetNodesfromPatch_Chunk(d_all_patches_chunk,d_cells,allTetsNodesFromPatch_Array,amountOfTetsinOnePatch, additionalBlocksPerPatch,threadsPerBlock, i)
    #tid = (threadIdx().x - 1) 
    tid = (threadIdx().x - 1) + (blockIdx().x - 1) * blockDim().x
    bid = blockIdx().x
    totalThreads = blockDim().x * gridDim().x
    tid1 = ((tid+((i-1)*amountOfTetsinOnePatch))%(threadsPerBlock*additionalBlocksPerPatch))
    #tid1 = ((tid+((i-1)*amountOfTetsinOnePatch)))
    if (tid1 + 1 > amountOfTetsinOnePatch)
        #@cuprintln("thread $tid, block $bid, totalThreads $totalThreads")
        return nothing 
    end
    bid1 = floor(Int,((bid+(i-1)*additionalBlocksPerPatch)-1)/additionalBlocksPerPatch)+1
    if d_all_patches_chunk[tid1 + 1] != 0
        allTetsNodesFromPatch_Array[bid1, (tid1*4)+1] = d_cells[d_all_patches_chunk[tid1 + 1]].nodes[1]
        allTetsNodesFromPatch_Array[bid1, (tid1*4)+2] = d_cells[d_all_patches_chunk[tid1 + 1]].nodes[2]
        allTetsNodesFromPatch_Array[bid1, (tid1*4)+3] = d_cells[d_all_patches_chunk[tid1 + 1]].nodes[3]
        allTetsNodesFromPatch_Array[bid1, (tid1*4)+4] = d_cells[d_all_patches_chunk[tid1 + 1]].nodes[4]
    end
    return nothing
end   

function parallel_mergeTetNodesfromPatchAndUnique_Chunk(blocksPerGrid, threadsPerBlock, d_all_patches, d_cells, d_allTetsNodesFromPatch_Array, amountOfTetsinOnePatch, sizeAllPatches, additionalBlocksPerPatch)
    for i in 1:sizeAllPatches
        @cuda blocks = blocksPerGrid threads = threadsPerBlock parallel_mergeAllTetNodesfromPatch_Chunk(d_all_patches[i,:],d_cells,d_allTetsNodesFromPatch_Array,amountOfTetsinOnePatch, additionalBlocksPerPatch,threadsPerBlock, i)
        synchronize()
    end
    allTetsNodesFromPatch_Array = zeros(Int, sizeAllPatches,amountOfTetsinOnePatch*4) 
    copyto!(allTetsNodesFromPatch_Array,d_allTetsNodesFromPatch_Array)
    b = Array{Array{Int64},1}()
    for i in 1:sizeAllPatches
        push!(b,unique(allTetsNodesFromPatch_Array[i,:]))
    end
    return b 
end

function parallel_create_PatchOneRing_New_Chunk(blocksPerGrid, threadsPerBlock, d_all_patches, d_cells, d_allTetsNodesFromPatch_Array, amountOfTetsinOnePatch, sizeAllPatches, additionalBlocksPerPatch)
    b =  parallel_mergeTetNodesfromPatchAndUnique_Chunk(blocksPerGrid, threadsPerBlock, d_all_patches, d_cells, d_allTetsNodesFromPatch_Array, amountOfTetsinOnePatch, sizeAllPatches, additionalBlocksPerPatch)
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


#input: nodes
function calculateEdgeLength(a,b)
    calculatedVector = (b.x - a.x)
    #length = sqrt( (calculatedVector[1])^2 + (calculatedVector[2])^2 + (calculatedVector[3])^2)
    return calculatedVector
end

function parallel_initializeGEO_While_3D(d_GEO,d_cells,d_nodesA,amountOfThreadsForGEO)
    tid1 = (threadIdx().x - 1) + (blockIdx().x - 1) * blockDim().x
    bid = blockIdx().x
    totalThreads = blockDim().x * gridDim().x
    #tid1 = tid+((i-1)*amountOfTetsinOnePatch) 

    if (tid1 + 1 > amountOfThreadsForGEO)
        #@cuprintln("thread $tid, block $bid, totalThreads $totalThreads")
        return nothing 
    end
    while tid1 < amountOfThreadsForGEO
        # e1_2 
        d_GEO[(tid1*6)+1,1] = abs(calculateEdgeLength(d_nodesA[d_cells[tid1+1].nodes[1]],d_nodesA[d_cells[tid1+1].nodes[2]])[1])
        d_GEO[(tid1*6)+1,2] = abs(calculateEdgeLength(d_nodesA[d_cells[tid1+1].nodes[1]],d_nodesA[d_cells[tid1+1].nodes[2]])[2])
        d_GEO[(tid1*6)+1,3] = abs(calculateEdgeLength(d_nodesA[d_cells[tid1+1].nodes[1]],d_nodesA[d_cells[tid1+1].nodes[2]])[3])
         # e1_3 
        d_GEO[(tid1*6)+2,1] = abs(calculateEdgeLength(d_nodesA[d_cells[tid1+1].nodes[1]],d_nodesA[d_cells[tid1+1].nodes[3]])[1])
        d_GEO[(tid1*6)+2,2] = abs(calculateEdgeLength(d_nodesA[d_cells[tid1+1].nodes[1]],d_nodesA[d_cells[tid1+1].nodes[3]])[2])
        d_GEO[(tid1*6)+2,3] = abs(calculateEdgeLength(d_nodesA[d_cells[tid1+1].nodes[1]],d_nodesA[d_cells[tid1+1].nodes[3]])[3])
        # e2_3 
        d_GEO[(tid1*6)+3,1] = abs(calculateEdgeLength(d_nodesA[d_cells[tid1+1].nodes[2]],d_nodesA[d_cells[tid1+1].nodes[3]])[1])
        d_GEO[(tid1*6)+3,2] = abs(calculateEdgeLength(d_nodesA[d_cells[tid1+1].nodes[2]],d_nodesA[d_cells[tid1+1].nodes[3]])[2])
        d_GEO[(tid1*6)+3,3] = abs(calculateEdgeLength(d_nodesA[d_cells[tid1+1].nodes[2]],d_nodesA[d_cells[tid1+1].nodes[3]])[3])
        # e1_4 
        d_GEO[(tid1*6)+4,1] = abs(calculateEdgeLength(d_nodesA[d_cells[tid1+1].nodes[1]],d_nodesA[d_cells[tid1+1].nodes[4]])[1])
        d_GEO[(tid1*6)+4,2] = abs(calculateEdgeLength(d_nodesA[d_cells[tid1+1].nodes[1]],d_nodesA[d_cells[tid1+1].nodes[4]])[2])
        d_GEO[(tid1*6)+4,3] = abs(calculateEdgeLength(d_nodesA[d_cells[tid1+1].nodes[1]],d_nodesA[d_cells[tid1+1].nodes[4]])[3])
        # e2_4
        d_GEO[(tid1*6)+5,1] = abs(calculateEdgeLength(d_nodesA[d_cells[tid1+1].nodes[2]],d_nodesA[d_cells[tid1+1].nodes[4]])[1])
        d_GEO[(tid1*6)+5,2] = abs(calculateEdgeLength(d_nodesA[d_cells[tid1+1].nodes[2]],d_nodesA[d_cells[tid1+1].nodes[4]])[2])
        d_GEO[(tid1*6)+5,3] = abs(calculateEdgeLength(d_nodesA[d_cells[tid1+1].nodes[2]],d_nodesA[d_cells[tid1+1].nodes[4]])[3])
        # e3_4 
        d_GEO[(tid1*6)+6,1] = abs(calculateEdgeLength(d_nodesA[d_cells[tid1+1].nodes[3]],d_nodesA[d_cells[tid1+1].nodes[4]])[1])
        d_GEO[(tid1*6)+6,2] = abs(calculateEdgeLength(d_nodesA[d_cells[tid1+1].nodes[3]],d_nodesA[d_cells[tid1+1].nodes[4]])[2])
        d_GEO[(tid1*6)+6,3] = abs(calculateEdgeLength(d_nodesA[d_cells[tid1+1].nodes[3]],d_nodesA[d_cells[tid1+1].nodes[4]])[3])

        tid1 += totalThreads
    end 
    return nothing 
end

function parallel_initializeVAL_While_3D(d_dictionary, d_cells, d_VAL_Array,amountOfThreadsForVAL)
    tid1 = (threadIdx().x - 1) + (blockIdx().x - 1) * blockDim().x
    totalThreads = blockDim().x * gridDim().x
    #tid1 = tid+((i-1)*amountOfTetsinOnePatch) 
    if (tid1 + 1 > amountOfThreadsForVAL)
        #@cuprintln("thread $tid, block $bid, totalThreads $totalThreads")
        return nothing 
    end

    while tid1 <  amountOfThreadsForVAL
        d_VAL_Array[(tid1*4) + 1] = d_dictionary[d_cells[tid1 + 1].nodes[1]]
        d_VAL_Array[(tid1*4) + 2] = d_dictionary[d_cells[tid1 + 1].nodes[2]]
        d_VAL_Array[(tid1*4) + 3] = d_dictionary[d_cells[tid1 + 1].nodes[3]]
        d_VAL_Array[(tid1*4) + 4] = d_dictionary[d_cells[tid1 + 1].nodes[4]]


        tid1 += totalThreads
    end 
    return nothing 
end

#NBH alternative Version, die optimierung erklären, vorher war esj anders 
function initializeNBH_3D(grid, top)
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
            for k in 1:4
                if(getcells(grid,j).nodes[k] == i)
                    NBH[h] = ((j-1) * 4) + k
                end
            end             
        end 
    end
    #v1 = 1; v2 = 2,4,7; v4= 3,... usw. 
    return NBH, soiV 
        
end

function caluculateSoiVSum_3D(soiV,grid)
    s = size(getcells(grid))[1]
    a = zeros(Int64,s)
    
    q = 0
    j = 0
    q_help = 0
    for i in 2:s
        q = sum(soiV[1+j*4:((i-1)*4)])
        q_help += q 
        a[i] = q_help 
        j += 1
    end 
   
    return a
end

#a1*((-lambda)^2*x1^2 + x2*(2*(-lambda)*x1 + x2)) + a2*((-lambda)^2 * x1*y1 + (-lambda)*x1*y2 + x2*((-lambda)*y1 + y2)) + a3*((-lambda)^2 * x1 * z1 + (-lambda)*x1*z2 + x2*((-lambda)*z1 + z2)) + b1*((-lambda)^2 * x1*y1 + (-lambda)*x1*y2 + x2*((-lambda)*y1 + y2)) + b2*(y1*((-lambda)^2 * y1 + 2*(-lambda)*y2) + y2^2) + b3*(z1*((-lambda)^2 * y1 + (-lambda) * y2) + (-lambda)*y1*z2 + y2*z2) + c1*((-lambda)^2 * x1 * z1 + (-lambda) * x1*z2 + x2*((-lambda) * z1 + z2)) + c2*(z1 * ((-lambda)^2 * y1 + (-lambda)*y2) + (-lambda)*y1*z2 + y2*z2) + z1*(c3*(-lambda)^2 * z1 + 2 * c3*(-lambda)*z2) + c3*z2^2

gh(lambda,x1,x2,y1,y2,z1,z2,phi_k,Φᵢ,a1,a2,a3,b1,b2,b3,c1,c2,c3) = (lambda*abs(Φᵢ-phi_k))+phi_k+(sqrt(a1*(x1*(x1 - 2*lambda*x2) + lambda^2 * x2^2) + a2*(x1*(y1 - lambda*y2) - lambda*x2*y1 + lambda^2 * x2 * y2) + a3*(x1*(z1 - lambda*z2) - lambda*x2*z1 + lambda^2 * x2*z2) + b1*(x1*(y1 - lambda*y2) - lambda*x2*y1 + lambda^2 * x2 * y2) + b2*(y1^2 + y2*(lambda^2 * y2 - 2*lambda*y1)) + b3*(y1*z1 - lambda*y1*z2 + y2*(lambda^2 * z2 - lambda * z1)) + c1 * (x1 * (z1 - lambda * z2) - lambda * x2 * z1 + lambda^2 * x2 * z2) + c2 * (y1 * z1 - lambda * y1 * z2 + y2 * (lambda^2 * z2 - lambda * z1)) + z1 * (c3 * z1 - 2 * c3 * lambda * z2) + c3 * lambda^2 * z2^2))
#((M[1,1]*x + M[1,2]*y + M[1,3]*z)^2 + (M[2,1]*x + M[2,2]*y + M[2,3]*z)^2 + (M[3,1]*x + M[3,2]*y + M[3,3]*z)^2)
#ghd(Φᵢ,x,y,z,M) = sqrt(x^2 + y^2 + z^2) + Φᵢ
ghd(Φᵢ,x,y,z,M) = sqrt(((M[1,1]*x + M[1,2]*y + M[1,3]*z)^2 + (M[2,1]*x + M[2,2]*y + M[2,3]*z)^2 + (M[3,1]*x + M[3,2]*y + M[3,3]*z)^2)) + Φᵢ
#gh(lambda,x1,x2,y1,y2,z1,z2,phi_k,phi_j,f) = (lambda*abs(phi_k-phi_j))+phi_k+(f*(sqrt((x1-lambda*x2)^2 + (y1-lambda*y2)^2 + (z1-lambda*z2)^2)))
gh1(lambda₁,lambda₂,phi_j,phi_k,Φₚ,a1,a2,a3,b1,b2,b3,c1,c2,c3) = lambda₁*phi_j + lambda₂*phi_k + (1-lambda₁-lambda₂)*Φₚ + sqrt(a1*lambda₁^2 + a2*lambda₁*lambda₂ + a3*lambda₁ + b1*lambda₁*lambda₂ + b2*lambda₂^2 + b3*lambda₂ + c1*lambda₁ + c2*lambda₂ + c3)
lambda₂(lambda₁,phi_j,phi_k,Φₚ,a1,a2,a3,b1,b2,b3) = (lambda₁*((phi_k-Φₚ)*b1 - (phi_j-Φₚ)*a1) + (phi_k-Φₚ)*b3 - (phi_j-Φₚ)*a3)/((phi_j-Φₚ)*a2 - (phi_k-Φₚ)*b2)
function localSolver2D_2(targetNode,otherNode1,otherNode2,otherNodeX1_2,otherNodeY1_2,otherNodeZ1_2,otherNodeX1_target,otherNodeY1_target,otherNodeZ1_target,otherNodeX2_target,otherNodeY2_target,otherNodeZ2_target,M,VALout,VALin,rComp,idx,rCompidx1,rCompidx2)
    f = 1
    if (otherNode1 < otherNode2)
        #node1 ist der Node mit der kürzeren Zeit als node2, dies ist wichtig um die Gleichung aus dem Paper zu erfüllen
        phi_k = otherNode1
        phi_j = otherNode2
        
        x_1 = otherNodeX1_target
        y_1 = otherNodeY1_target
        z_1 = otherNodeZ1_target
        x_2 = otherNodeX1_2
        y_2 = otherNodeY1_2
        z_2 = otherNodeZ1_2
        t = phi_k - phi_j
    else
        phi_k = otherNode2
        phi_j = otherNode1
        
        x_1 = otherNodeX2_target
        y_1 = otherNodeY2_target
        z_1 = otherNodeZ2_target
        x_2 = otherNodeX1_2
        y_2 = otherNodeY1_2
        z_2 = otherNodeZ1_2
        t = phi_k - phi_j
    end

    if ((-2*x_1*x_2*abs(t)^2 - 2*y_1*y_2*abs(t)^2 - 2*z_1*z_2*abs(t)^2 + 2*f^2 * x_2^2 * y_1 * y_2 + 2 * f^2 * x_1 * x_2 * y_2^2 + 2 * f^2 * x_2^2 * z_1 * z_2 + 2 * f^2 * x_1 * x_2 * z_2^2 + 2 * f^2 * x_1 * x_2^3 + 2*f^2 * y_1 * y_2 * z_2^2 + 2 * f^2 * y_2^2 * z_1 * z_2 + 2*f^2 * y_1 * y_2^3 + 2 * f^2 * z_1 * z_2^3)^2 - 4*(x_1^2 * abs(t)^2 + y_1^2 * abs(t)^2 + z_1^2 * abs(t)^2 - 2 * f^2 * x_1 * x_2 * y_1 * y_2 - 2 * f^2 * x_1 * x_2 * z_1 * z_2 + f^2 * (-x_1^2) * x_2^2 - 2 * f^2 * y_1 * y_2 * z_1 * z_2 - f^2 * y_1^2 * y_2^2 - f^2 * z_1^2 * z_2^2) * (x_2^2 * abs(t)^2 + y_2^2 * abs(t)^2 + z_2^2 * abs(t)^2 - 2*f^2 * x_2^2 * y_2^2 - 2 * f^2*x_2^2 * z_2^2 - f^2 * x_2^4 - 2 * f^2 * y_2^2 * z_2^2 - f^2 * y_2^4 - f^2 * z_2^4) < 0.0)
        r1 = -1.0
        r2 = -1.0 
    else
        r1 = (-sqrt((-2*x_1*x_2*abs(t)^2 - 2*y_1*y_2*abs(t)^2 - 2*z_1*z_2*abs(t)^2 + 2*f^2 * x_2^2 * y_1 * y_2 + 2 * f^2 * x_1 * x_2 * y_2^2 + 2 * f^2 * x_2^2 * z_1 * z_2 + 2 * f^2 * x_1 * x_2 * z_2^2 + 2 * f^2 * x_1 * x_2^3 + 2*f^2 * y_1 * y_2 * z_2^2 + 2 * f^2 * y_2^2 * z_1 * z_2 + 2*f^2 * y_1 * y_2^3 + 2 * f^2 * z_1 * z_2^3)^2 - 4*(x_1^2 * abs(t)^2 + y_1^2 * abs(t)^2 + z_1^2 * abs(t)^2 - 2 * f^2 * x_1 * x_2 * y_1 * y_2 - 2 * f^2 * x_1 * x_2 * z_1 * z_2 + f^2 * (-x_1^2) * x_2^2 - 2 * f^2 * y_1 * y_2 * z_1 * z_2 - f^2 * y_1^2 * y_2^2 - f^2 * z_1^2 * z_2^2) * (x_2^2 * abs(t)^2 + y_2^2 * abs(t)^2 + z_2^2 * abs(t)^2 - 2*f^2 * x_2^2 * y_2^2 - 2 * f^2*x_2^2 * z_2^2 - f^2 * x_2^4 - 2 * f^2 * y_2^2 * z_2^2 - f^2 * y_2^4 - f^2 * z_2^4)) + 2*x_1*x_2 * abs(t)^2 + 2 * y_1 * y_2 * abs(t)^2 + 2 * z_1 * z_2 * abs(t)^2 - 2 * f^2 * x_2^2 * y_1 * y_2 - 2 * f^2 * x_1 * x_2 * y_2^2 - 2*f^2 * x_2^2 * z_1 * z_2 - 2*f^2 * x_1 * x_2 * z_2^2 - 2*f^2 * x_1 * x_2^3 - 2 * f^2 * y_1 * y_2 * z_2^2 - 2 * f^2 * y_2^2 * z_1 * z_2 - 2 * f^2 * y_1 * y_2^3 - 2 * f^2 * z_1 * z_2^3)/(2 * (x_2^2 * abs(t)^2 + y_2^2 * abs(t)^2 + z_2^2 * abs(t)^2 - 2*f^2 * x_2^2 * y_2^2 - 2*f^2 * x_2^2 * z_2^2 - f^2 * x_2^4 - 2*f^2 * y_2^2 * z_2^2 - f^2 * y_2^4 - f^2 * z_2^4))
        r2 = (sqrt((-2*x_1*x_2*abs(t)^2 - 2*y_1*y_2*abs(t)^2 - 2*z_1*z_2*abs(t)^2 + 2*f^2 * x_2^2 * y_1 * y_2 + 2 * f^2 * x_1 * x_2 * y_2^2 + 2 * f^2 * x_2^2 * z_1 * z_2 + 2 * f^2 * x_1 * x_2 * z_2^2 + 2 * f^2 * x_1 * x_2^3 + 2*f^2 * y_1 * y_2 * z_2^2 + 2 * f^2 * y_2^2 * z_1 * z_2 + 2*f^2 * y_1 * y_2^3 + 2 * f^2 * z_1 * z_2^3)^2 - 4*(x_1^2 * abs(t)^2 + y_1^2 * abs(t)^2 + z_1^2 * abs(t)^2 - 2 * f^2 * x_1 * x_2 * y_1 * y_2 - 2 * f^2 * x_1 * x_2 * z_1 * z_2 + f^2 * (-x_1^2) * x_2^2 - 2 * f^2 * y_1 * y_2 * z_1 * z_2 - f^2 * y_1^2 * y_2^2 - f^2 * z_1^2 * z_2^2) * (x_2^2 * abs(t)^2 + y_2^2 * abs(t)^2 + z_2^2 * abs(t)^2 - 2*f^2 * x_2^2 * y_2^2 - 2 * f^2*x_2^2 * z_2^2 - f^2 * x_2^4 - 2 * f^2 * y_2^2 * z_2^2 - f^2 * y_2^4 - f^2 * z_2^4)) + 2*x_1*x_2 * abs(t)^2 + 2 * y_1 * y_2 * abs(t)^2 + 2 * z_1 * z_2 * abs(t)^2 - 2 * f^2 * x_2^2 * y_1 * y_2 - 2 * f^2 * x_1 * x_2 * y_2^2 - 2*f^2 * x_2^2 * z_1 * z_2 - 2*f^2 * x_1 * x_2 * z_2^2 - 2*f^2 * x_1 * x_2^3 - 2 * f^2 * y_1 * y_2 * z_2^2 - 2 * f^2 * y_2^2 * z_1 * z_2 - 2 * f^2 * y_1 * y_2^3 - 2 * f^2 * z_1 * z_2^3)/(2 * (x_2^2 * abs(t)^2 + y_2^2 * abs(t)^2 + z_2^2 * abs(t)^2 - 2*f^2 * x_2^2 * y_2^2 - 2*f^2 * x_2^2 * z_2^2 - f^2 * x_2^4 - 2*f^2 * y_2^2 * z_2^2 - f^2 * y_2^4 - f^2 * z_2^4))
    end
    
    re1 = gh(r1,x_1,x_2,y_1,y_2,z_1,z_2,phi_k,phi_j,f)
    re2 = gh(r2,x_1,x_2,y_1,y_2,z_1,z_2,phi_k,phi_j,f)

    if r1 > 0.0 && r1 < 1.0
        rComp[idx,rCompidx1] = re1 
    elseif r2 > 0.0 && r2 < 1.0
        rComp[idx,rCompidx2] = re2
    end
   
    return nothing
end
function localSolver2D_3(targetNode,otherNode1,otherNode2,otherNodeX1_2,otherNodeY1_2,otherNodeZ1_2,otherNodeX1_target,otherNodeY1_target,otherNodeZ1_target,otherNodeX2_target,otherNodeY2_target,otherNodeZ2_target,M,VALout,VALin,rComp,idx,rCompidx1,rCompidx2)

    if (otherNode1 < otherNode2)
        #node1 ist der Node mit der kürzeren Zeit als node2, dies ist wichtig um die Gleichung aus dem Paper zu erfüllen
        phi_k = otherNode1
        phi_j = otherNode2
        
        x1 = otherNodeX1_target
        y1 = otherNodeY1_target
        z1 = otherNodeZ1_target
        x2 = otherNodeX1_2
        y2 = otherNodeY1_2
        z2 = otherNodeZ1_2
        t = (phi_k - phi_j)^2
    else
        phi_k = otherNode2
        phi_j = otherNode1
        
        x1 = otherNodeX2_target
        y1 = otherNodeY2_target
        z1 = otherNodeZ2_target
        x2 = otherNodeX1_2
        y2 = otherNodeY1_2
        z2 = otherNodeZ1_2
        t = (phi_k - phi_j)^2
    end
    #k = sqrt(t)
    a1 = M[1,1] 
    a2 = M[2,1]
    a3 = M[3,1]
    b1 = M[1,2]
    b2 = M[2,2]
    b3 = M[3,2]
    c1 = M[1,3]
    c2 = M[2,3]
    c3 = M[3,3]

    p₁₂ = x2*(a1*x1 + b1*y1) + y2*(a2*x1 + b2*y1) + z2*(a3*x1 + b3*y1) + z1*(c1*x2 + c2*y2 + c3*z2)
    p₁₁ = a1*x2^2 + a2*x2*y2 + a3*x2*z2 + b1*x2*y2 + b2*y2^2 + b3*y2*z2 + c1*x2*z2 + c2*y2*z2 + c3*z2^2
    p₂₂ = a1*x1^2 + a2*x1*y1 + a3*x1*z1 + b1*x1*y1 + b2*y1^2 + b3*y1*z1 + c1*x1*z1 + c2*y1*z1 + c3*z1^2

    # p₁₂ = (permutedims(w1) * M * w2)[1]
    # p₁₁ = (permutedims(w1) * M * w1)[1]
    # p₂₂ = (permutedims(w2) * M * w2)[1]
   
    if ((4*(-p₁₂*t + p₁₁*p₁₂)^2 - 4*(p₁₁*t - (p₁₁)^2)*(p₂₂*t - (p₁₂)^2)) < 0.0)
        r1 = -1.0
        r2 = -1.0 
    else
        r1 = (-(-2*p₁₂*t + 2*p₁₁*p₁₂) + sqrt(4*(-p₁₂*t + p₁₁*p₁₂)^2 - 4*(p₁₁*t - (p₁₁)^2)*(p₂₂*t - (p₁₂)^2)))/(2*(p₁₁*t - (p₁₁)^2))
        r2 = (-(-2*p₁₂*t + 2*p₁₁*p₁₂) - sqrt(4*(-p₁₂*t + p₁₁*p₁₂)^2 - 4*(p₁₁*t - (p₁₁)^2)*(p₂₂*t - (p₁₂)^2)))/(2*(p₁₁*t - (p₁₁)^2))
        # r1 = (-(2*p₁₂*t - 2*p₁₁*p₁₂) + sqrt(4*(p₁₂*t - p₁₁*p₁₂)^2 - 4*(p₁₁*t - (p₁₁)^2)*(p₂₂*t - (p₁₂)^2)))/(2*(p₁₁*t - (p₁₁)^2))
        # r2 = (-(2*p₁₂*t - 2*p₁₁*p₁₂) - sqrt(4*(p₁₂*t - p₁₁*p₁₂)^2 - 4*(p₁₁*t - (p₁₁)^2)*(p₂₂*t - (p₁₂)^2)))/(2*(p₁₁*t - (p₁₁)^2))
        # r1 = (- p₁₂ + k*sqrt((p₁₁ * p₂₂ - (p₁₂)^2)/(p₁₁ - t)))/p₁₁
        # r2 = (- p₁₂ - k*sqrt((p₁₁ * p₂₂ - (p₁₂)^2)/(p₁₁ - t)))/p₁₁    
    end

    re1 = gh(r1,x1,x2,y1,y2,z1,z2,phi_k,phi_j,a1,a2,a3,b1,b2,b3,c1,c2,c3)
    re2 = gh(r1,x1,x2,y1,y2,z1,z2,phi_k,phi_j,a1,a2,a3,b1,b2,b3,c1,c2,c3)


    if r1 > 0.0 && r1 < 1.0
        rComp[idx,rCompidx1] = re1 
    elseif r2 > 0.0 && r2 < 1.0
        rComp[idx,rCompidx2] = re2
    end
   
    return nothing
end

function localSolver3D_1(targetNode,otherNode1,otherNode2,otherNode3,otherNodeX1_2,otherNodeY1_2,otherNodeZ1_2,otherNodeX2_3,otherNodeY2_3,otherNodeZ2_3,otherNodeX3_1,otherNodeY3_1,otherNodeZ3_1,otherNodeX1_target,otherNodeY1_target,otherNodeZ1_target,otherNodeX2_target,otherNodeY2_target,otherNodeZ2_target,otherNodeX3_target,otherNodeY3_target,otherNodeZ3_target,M,VALout,VALin,rComp,idx)
   
   
   
    #targetNode,otherNode1,otherNode2,otherNode3,otherNodeX1_2,otherNodeY1_2,otherNodeZ1_2,otherNodeX2_3,otherNodeY2_3,otherNodeZ2_3,otherNodeX3_1,otherNodeY3_1,otherNodeZ3_1,otherNodeX1_target,otherNodeY1_target,otherNodeZ1_target,otherNodeX2_target,otherNodeY2_target,otherNodeZ2_target,otherNodeX3_target,otherNodeY3_target,otherNodeZ3_target,M,VALout,VALin,rComp,idx = v2,v1,v3,v4,x1_3,y1_3,z1_3,x3_4,y3_4,z3_4,x1_4,y1_4,z1_4,x1_2,y1_2,z1_2,x2_3,y2_3,z2_3,x2_4,y2_4,z2_4,M,VALout,VALin,rComp,idx
    
    
    
    if (otherNode1 <= otherNode2)
        if (otherNode1 <= otherNode3)
            phi_j = otherNode1
            if otherNode2 <= otherNode3
                phi_k = otherNode2
                Φₚ = otherNode3

                #e1_3
                e1_3X = otherNodeX3_1
                e1_3Y = otherNodeY3_1
                e1_3Z = otherNodeZ3_1
                #e2_3
                e2_3X = otherNodeX2_3
                e2_3Y = otherNodeY2_3
                e2_3Z = otherNodeZ2_3
                #e3_4
                e3_4X = otherNodeX3_target
                e3_4Y = otherNodeY3_target
                e3_4Z = otherNodeZ3_target




            else
                phi_k = otherNode3
                Φₚ = otherNode2

                #e1_3
                e1_3X = otherNodeX1_2
                e1_3Y = otherNodeY1_2
                e1_3Z = otherNodeZ1_2
                #e2_3
                e2_3X = otherNodeX2_3
                e2_3Y = otherNodeY2_3
                e2_3Z = otherNodeZ2_3
                #e3_4
                e3_4X = otherNodeX2_target
                e3_4Y = otherNodeY2_target
                e3_4Z = otherNodeZ2_target
            end
        else
            phi_j = otherNode3
            phi_k = otherNode1
            Φₚ = otherNode2

            #e1_3
            e1_3X = otherNodeX2_3
            e1_3Y = otherNodeY2_3
            e1_3Z = otherNodeZ2_3
            #e2_3
            e2_3X = otherNodeX1_2
            e2_3Y = otherNodeY1_2
            e2_3Z = otherNodeZ1_2
            #e3_4
            e3_4X = otherNodeX2_target
            e3_4Y = otherNodeY2_target
            e3_4Z = otherNodeZ2_target

        end
    else
        if (otherNode2 <= otherNode3)
            phi_j = otherNode2
            if otherNode1 <= otherNode3
                phi_k = otherNode1
                Φₚ = otherNode3

                #e1_3
                e1_3X = otherNodeX2_3
                e1_3Y = otherNodeY2_3
                e1_3Z = otherNodeZ2_3
                #e2_3
                e2_3X = otherNodeX3_1
                e2_3Y = otherNodeY3_1
                e2_3Z = otherNodeZ3_1
                #e3_4
                e3_4X = otherNodeX3_target
                e3_4Y = otherNodeY3_target
                e3_4Z = otherNodeZ3_target

            else
                phi_k = otherNode3
                Φₚ = otherNode1

                #e1_3
                e1_3X = otherNodeX1_2
                e1_3Y = otherNodeY1_2
                e1_3Z = otherNodeZ1_2
                #e2_3
                e2_3X = otherNodeX3_1
                e2_3Y = otherNodeY3_1
                e2_3Z = otherNodeZ3_1
                #e3_4
                e3_4X = otherNodeX1_target
                e3_4Y = otherNodeY1_target
                e3_4Z = otherNodeZ1_target

            end
        else
            phi_j = otherNode3
            phi_k = otherNode2
            Φₚ = otherNode1

            #e1_3
            e1_3X = otherNodeX3_1
            e1_3Y = otherNodeY3_1
            e1_3Z = otherNodeZ3_1
            #e2_3
            e2_3X = otherNodeX1_2
            e2_3Y = otherNodeY1_2
            e2_3Z = otherNodeZ1_2
            #e3_4
            e3_4X = otherNodeX1_target
            e3_4Y = otherNodeY1_target
            e3_4Z = otherNodeZ1_target

        end
    end

    if phi_j >= 1000.0
        if VALin[idx] == 0.0
            VALout[idx] -= 1000.0
        end
        return nothing
    end

    a1 = M[1,1] * e1_3X * e1_3X + M[2,1] * e1_3X * e1_3Y + M[3,1] * e1_3X * e1_3Z + M[1,2] * e1_3X * e1_3Y + M[2,2] * e1_3Y * e1_3Y + M[3,2] * e1_3Y * e1_3Z + M[1,3] * e1_3X * e1_3Z + M[2,3] * e1_3Y * e1_3Z + M[3,3] * e1_3Z * e1_3Z
    a2 = M[1,1] * e2_3X * e1_3X + M[2,1] * e1_3X * e2_3Y + M[3,1] * e1_3X * e2_3Z + M[1,2] * e2_3X * e1_3Y + M[2,2] * e2_3Y * e1_3Y + M[3,2] * e1_3Y * e2_3Z + M[1,3] * e2_3X * e1_3Z + M[2,3] * e2_3Y * e1_3Z + M[3,3] * e2_3Z * e1_3Z
    a3 = M[1,1] * e3_4X * e1_3X + M[2,1] * e1_3X * e3_4Y + M[3,1] * e1_3X * e3_4Z + M[1,2] * e3_4X * e1_3Y + M[2,2] * e3_4Y * e1_3Y + M[3,2] * e1_3Y * e3_4Z + M[1,3] * e3_4X * e1_3Z + M[2,3] * e3_4Y * e1_3Z + M[3,3] * e3_4Z * e1_3Z
    b1 = M[1,1] * e1_3X * e2_3X + M[2,1] * e2_3X * e1_3Y + M[3,1] * e2_3X * e1_3Z + M[1,2] * e1_3X * e2_3Y + M[2,2] * e1_3Y * e2_3Y + M[3,2] * e2_3Y * e1_3Z + M[1,3] * e1_3X * e2_3Z + M[2,3] * e1_3Y * e2_3Z + M[3,3] * e1_3Z * e2_3Z
    b2 = M[1,1] * e2_3X * e2_3X + M[2,1] * e2_3X * e2_3Y + M[3,1] * e2_3X * e2_3Z + M[1,2] * e2_3X * e2_3Y + M[2,2] * e2_3Y * e2_3Y + M[3,2] * e2_3Y * e2_3Z + M[1,3] * e2_3X * e2_3Z + M[2,3] * e2_3Y * e2_3Z + M[3,3] * e2_3Z * e2_3Z
    b3 = M[1,1] * e3_4X * e2_3X + M[2,1] * e2_3X * e3_4Y + M[3,1] * e2_3X * e3_4Z + M[1,2] * e3_4X * e2_3Y + M[2,2] * e3_4Y * e2_3Y + M[3,2] * e2_3Y * e3_4Z + M[1,3] * e3_4X * e2_3Z + M[2,3] * e3_4Y * e2_3Z + M[3,3] * e3_4Z * e2_3Z
    c1 = M[1,1] * e1_3X * e3_4X + M[2,1] * e3_4X * e1_3Y + M[3,1] * e3_4X * e1_3Z + M[1,2] * e1_3X * e3_4Y + M[2,2] * e1_3Y * e3_4Y + M[3,2] * e3_4Y * e1_3Z + M[1,3] * e1_3X * e3_4Z + M[2,3] * e1_3Y * e3_4Z + M[3,3] * e1_3Z * e3_4Z
    c2 = M[1,1] * e2_3X * e3_4X + M[2,1] * e3_4X * e2_3Y + M[3,1] * e3_4X * e2_3Z + M[1,2] * e2_3X * e3_4Y + M[2,2] * e2_3Y * e3_4Y + M[3,2] * e3_4Y * e2_3Z + M[1,3] * e2_3X * e3_4Z + M[2,3] * e2_3Y * e3_4Z + M[3,3] * e2_3Z * e3_4Z
    c3 = M[1,1] * e3_4X * e3_4X + M[2,1] * e3_4X * e3_4Y + M[3,1] * e3_4X * e3_4Z + M[1,2] * e3_4X * e3_4Y + M[2,2] * e3_4Y * e3_4Y + M[3,2] * e3_4Y * e3_4Z + M[1,3] * e3_4X * e3_4Z + M[2,3] * e3_4Y * e3_4Z + M[3,3] * e3_4Z * e3_4Z

    
    zwischenschritt = (a1 - ((a1^2)/((phi_j-Φₚ)^2))) + ((((phi_k-Φₚ)*b1*a2 - (phi_j-Φₚ)*a1*a2)+((phi_k-Φₚ)*(b1^2) - (phi_j-Φₚ)*a1*b1))/((phi_j-Φₚ)*a2 - (phi_k-Φₚ)*b2)) - (((phi_k-Φₚ)*b1*2*a1*a2 - (phi_j-Φₚ)*a1*2*a1*a2)/(((phi_j-Φₚ)^2) * ((phi_j-Φₚ)*a2 - (phi_k-Φₚ)*b2))) + ((((phi_k-Φₚ)*b1 - (phi_j-Φₚ)*a1)^2)*(b2 - ((a2^2)/(phi_j-Φₚ)^2))/(((phi_j-Φₚ)*a2 - (phi_k-Φₚ)*b2)^2))
    p = ((((phi_k-Φₚ)*b3*a2 - (phi_j-Φₚ)*a3*a2 + (phi_k-Φₚ)*b3*b1 - (phi_j-Φₚ)*a3*b1)/((phi_j-Φₚ)*a2 - (phi_k-Φₚ)*b2)) - (((phi_k-Φₚ)*b3*2*a1*a2)/(((phi_j-Φₚ)*a2 - (phi_k-Φₚ)*b2)*((phi_j-Φₚ)^2))) + (((phi_j-Φₚ)*a3*2*a1*a2)/(((phi_j-Φₚ)*a2 - (phi_k-Φₚ)*b2)*((phi_j-Φₚ)^2))) - ((2*a1*a3)/((phi_j-Φₚ)^2)) + c1 + a3 + ((((2*((phi_k-Φₚ)*b1 - (phi_j-Φₚ)*a1)*(phi_k-Φₚ)*b3) + (2*((phi_k-Φₚ)*b1 - (phi_j-Φₚ)*a1)*(-1*(phi_j-Φₚ)*a3)))*(b2 - ((a2^2)/(phi_j-Φₚ)^2)))/(((phi_j-Φₚ)*a2 - (phi_k-Φₚ)*b2)^2)) + (((((phi_k-Φₚ)*b1 - (phi_j-Φₚ)*a1)*b3) + (((phi_k-Φₚ)*b1 - (phi_j-Φₚ)*a1)*c2) + (((phi_k-Φₚ)*b1 - (phi_j-Φₚ)*a1)*(((-2*a2*a3)/((phi_j-Φₚ)^2)))))/((phi_j-Φₚ)*a2 - (phi_k-Φₚ)*b2)))/zwischenschritt
    q = ((((((phi_j-Φₚ)*a3)^2) + (((phi_k-Φₚ)*b3)^2) - ((phi_k-Φₚ)*(phi_j-Φₚ)*b3*a3*2))/((((phi_j-Φₚ)*a2 - (phi_k-Φₚ)*b2))^2))*(b2 - ((a2^2)/(phi_j-Φₚ)^2)) + (((((phi_k-Φₚ)*(b3^2)) - (phi_j-Φₚ)*a3*b3)+ (((phi_k-Φₚ)*b3*c2) - (phi_j-Φₚ)*a3*c2) + (((phi_k-Φₚ)*b3*((-2*a2*a3)/(phi_j-Φₚ)^2)) - ((phi_j-Φₚ)*a3*((-2*a2*a3)/(phi_j-Φₚ)^2))))/((phi_j-Φₚ)*a2 - (phi_k-Φₚ)*b2)) + c3 - (a3/((phi_j-Φₚ)^2)))/zwischenschritt
    
    if (((p/2)^2 - q) < 0.0)
        #lambda₁ 
        lambda₁₁ = -1
        lambda₁₂ = -1
        #lambda₂  
        lambda₂₁ = -1
        lambda₂₂ = -1
   else 
        #lambda₁ wird berechnet 
        lambda₁₁ = -(p/2) + sqrt(((p/2)^2) - q)
        lambda₁₂ = -(p/2) - sqrt(((p/2)^2) - q)
        #lambda₂ wird berechnet 
        lambda₂₁ = lambda₂(lambda₁₁,phi_j,phi_k,Φₚ,a1,a2,a3,b1,b2,b3)
        lambda₂₂ = lambda₂(lambda₁₂,phi_j,phi_k,Φₚ,a1,a2,a3,b1,b2,b3)
   end 
    re1 = gh1(lambda₁₁,lambda₂₁,phi_j,phi_k,Φₚ,a1,a2,a3,b1,b2,b3,c1,c2,c3)
    re2 = gh1(lambda₁₂,lambda₂₂,phi_j,phi_k,Φₚ,a1,a2,a3,b1,b2,b3,c1,c2,c3)
    #falls lambda nicht leer ist
    if lambda₁₁ > 0.0 && lambda₁₁ < 1.0 && lambda₂₁ > 0.0 && lambda₂₁ < 1.0
        rComp[idx,1] = re1
    elseif lambda₁₂ > 0.0 && lambda₁₂ < 1.0 && lambda₂₂ > 0.0 && lambda₂₂ < 1.0
        rComp[idx,2] = re2        
    else

        #localSolver2D_1 anwenden auf die drei faces
        localSolver2D_2(targetNode,otherNode1,otherNode2,otherNodeX1_2,otherNodeY1_2,otherNodeZ1_2,otherNodeX1_target,otherNodeY1_target,otherNodeZ1_target,otherNodeX2_target,otherNodeY2_target,otherNodeZ2_target,M,VALout,VALin,rComp,idx,3,4) #face 1,2,4, vertex 1 und vertex 2 Zeiten 
            
        localSolver2D_2(targetNode,otherNode1,otherNode3,otherNodeX3_1,otherNodeY3_1,otherNodeZ3_1,otherNodeX1_target,otherNodeY1_target,otherNodeZ1_target,otherNodeX3_target,otherNodeY3_target,otherNodeZ3_target,M,VALout,VALin,rComp,idx,5,6) #face 1,3,4, vertex 1 und vertex 3 Zeiten 

        localSolver2D_2(targetNode,otherNode2,otherNode3,otherNodeX2_3,otherNodeY2_3,otherNodeZ2_3,otherNodeX2_target,otherNodeY2_target,otherNodeZ2_target,otherNodeX3_target,otherNodeY3_target,otherNodeZ3_target,M,VALout,VALin,rComp,idx,7,8) #face 2,3,4, vertex 2 und vertex 3 Zeiten 
    
        if (rComp[idx,3] >= 1000.0 && rComp[idx,4] >= 1000.0 && rComp[idx,5] >= 1000.0 && rComp[idx,6] >= 1000.0 && rComp[idx,7] >= 1000.0 && rComp[idx,8] >= 1000.0)
            
            rComp[idx,9] = ghd(otherNode1, otherNodeX1_target,otherNodeY1_target,otherNodeZ1_target,M)
            rComp[idx,10] = ghd(otherNode2, otherNodeX2_target,otherNodeY2_target,otherNodeZ2_target,M)
            rComp[idx,11] = ghd(otherNode3, otherNodeX3_target,otherNodeY3_target,otherNodeZ3_target,M)

            if(rComp[idx,9] <  rComp[idx,10])
                result = rComp[idx,9]
            else
                result = rComp[idx,10]
            end 

            if(result < rComp[idx,11])
                resultEnd = result
            else
                resultEnd = rComp[idx,11]
            end
        else
            if(rComp[idx,3] < rComp[idx,4])
                result = rComp[idx,3]
            else
                result = rComp[idx,4]
            end
            if(rComp[idx,5] < rComp[idx,6])
                result1 = rComp[idx,5]
            else
                result1 = rComp[idx,6]
            end
            if(rComp[idx,7] < rComp[idx,8])
                result2 = rComp[idx,7]
            else
                result2 = rComp[idx,8]
            end

            if(result < result1)
                result3 = result
            else
                result3 = result1
            end
            if(result3 < result2)
                resultEnd = result3
            else
                resultEnd = result2    
            end
        end

        if VALin[idx] > resultEnd
            VALout[idx] = resultEnd
        else
            VALout[idx] = VALin[idx] 
        end
        return nothing
    end
  
    if (rComp[idx,1] < rComp[idx,2])
        result = rComp[idx,1]
    else
        result = rComp[idx,2]
    end
    if VALin[idx] > result
        VALout[idx] = result
    else
        VALout[idx] = VALin[idx] 
    end

    return nothing
end

function localSolver3D_2(targetNode,otherNode1,otherNode2,otherNode3,otherNodeX1_2,otherNodeY1_2,otherNodeZ1_2,otherNodeX2_3,otherNodeY2_3,otherNodeZ2_3,otherNodeX3_1,otherNodeY3_1,otherNodeZ3_1,otherNodeX1_target,otherNodeY1_target,otherNodeZ1_target,otherNodeX2_target,otherNodeY2_target,otherNodeZ2_target,otherNodeX3_target,otherNodeY3_target,otherNodeZ3_target,M,VALout,VALin,rComp,idx)
   
   
   
    #targetNode,otherNode1,otherNode2,otherNode3,otherNodeX1_2,otherNodeY1_2,otherNodeZ1_2,otherNodeX2_3,otherNodeY2_3,otherNodeZ2_3,otherNodeX3_1,otherNodeY3_1,otherNodeZ3_1,otherNodeX1_target,otherNodeY1_target,otherNodeZ1_target,otherNodeX2_target,otherNodeY2_target,otherNodeZ2_target,otherNodeX3_target,otherNodeY3_target,otherNodeZ3_target,M,VALout,VALin,rComp,idx = v4,v1,v2,v3,x1_2,y1_2,z1_2,x2_3,y2_3,z2_3,x1_3,y1_3,z1_3,x1_4,y1_4,z1_4,x2_4,y2_4,z2_4,x3_4,y3_4,z3_4,M,VALout,VALin,rComp,idx

    if (otherNode1 <= otherNode2)
        if (otherNode1 <= otherNode3)
            phi_j = otherNode1
            if otherNode2 <= otherNode3
                phi_k = otherNode2
                Φₚ = otherNode3

                #e1_3
                e1_3X = otherNodeX3_1
                e1_3Y = otherNodeY3_1
                e1_3Z = otherNodeZ3_1
                #e2_3
                e2_3X = otherNodeX2_3
                e2_3Y = otherNodeY2_3
                e2_3Z = otherNodeZ2_3
                #e3_4
                e3_4X = otherNodeX3_target
                e3_4Y = otherNodeY3_target
                e3_4Z = otherNodeZ3_target




            else
                phi_k = otherNode3
                Φₚ = otherNode2

                #e1_3
                e1_3X = otherNodeX1_2
                e1_3Y = otherNodeY1_2
                e1_3Z = otherNodeZ1_2
                #e2_3
                e2_3X = otherNodeX2_3
                e2_3Y = otherNodeY2_3
                e2_3Z = otherNodeZ2_3
                #e3_4
                e3_4X = otherNodeX2_target
                e3_4Y = otherNodeY2_target
                e3_4Z = otherNodeZ2_target
            end
        else
            phi_j = otherNode3
            phi_k = otherNode1
            Φₚ = otherNode2

            #e1_3
            e1_3X = otherNodeX2_3
            e1_3Y = otherNodeY2_3
            e1_3Z = otherNodeZ2_3
            #e2_3
            e2_3X = otherNodeX1_2
            e2_3Y = otherNodeY1_2
            e2_3Z = otherNodeZ1_2
            #e3_4
            e3_4X = otherNodeX2_target
            e3_4Y = otherNodeY2_target
            e3_4Z = otherNodeZ2_target

        end
    else
        if (otherNode2 <= otherNode3)
            phi_j = otherNode2
            if otherNode1 <= otherNode3
                phi_k = otherNode1
                Φₚ = otherNode3

                #e1_3
                e1_3X = otherNodeX2_3
                e1_3Y = otherNodeY2_3
                e1_3Z = otherNodeZ2_3
                #e2_3
                e2_3X = otherNodeX3_1
                e2_3Y = otherNodeY3_1
                e2_3Z = otherNodeZ3_1
                #e3_4
                e3_4X = otherNodeX3_target
                e3_4Y = otherNodeY3_target
                e3_4Z = otherNodeZ3_target

            else
                phi_k = otherNode3
                Φₚ = otherNode1

                #e1_3
                e1_3X = otherNodeX1_2
                e1_3Y = otherNodeY1_2
                e1_3Z = otherNodeZ1_2
                #e2_3
                e2_3X = otherNodeX3_1
                e2_3Y = otherNodeY3_1
                e2_3Z = otherNodeZ3_1
                #e3_4
                e3_4X = otherNodeX1_target
                e3_4Y = otherNodeY1_target
                e3_4Z = otherNodeZ1_target

            end
        else
            phi_j = otherNode3
            phi_k = otherNode2
            Φₚ = otherNode1

            #e1_3
            e1_3X = otherNodeX3_1
            e1_3Y = otherNodeY3_1
            e1_3Z = otherNodeZ3_1
            #e2_3
            e2_3X = otherNodeX1_2
            e2_3Y = otherNodeY1_2
            e2_3Z = otherNodeZ1_2
            #e3_4
            e3_4X = otherNodeX1_target
            e3_4Y = otherNodeY1_target
            e3_4Z = otherNodeZ1_target

        end
    end

    if phi_j >= 1000.0
        if VALin[idx] == 0.0
            VALout[idx] -= 1000.0
        end
        return nothing
    end

    a1 = M[1,1] * e1_3X * e1_3X + M[2,1] * e1_3X * e1_3Y + M[3,1] * e1_3X * e1_3Z + M[1,2] * e1_3X * e1_3Y + M[2,2] * e1_3Y * e1_3Y + M[3,2] * e1_3Y * e1_3Z + M[1,3] * e1_3X * e1_3Z + M[2,3] * e1_3Y * e1_3Z + M[3,3] * e1_3Z * e1_3Z
    a2 = M[1,1] * e2_3X * e1_3X + M[2,1] * e1_3X * e2_3Y + M[3,1] * e1_3X * e2_3Z + M[1,2] * e2_3X * e1_3Y + M[2,2] * e2_3Y * e1_3Y + M[3,2] * e1_3Y * e2_3Z + M[1,3] * e2_3X * e1_3Z + M[2,3] * e2_3Y * e1_3Z + M[3,3] * e2_3Z * e1_3Z
    a3 = M[1,1] * e3_4X * e1_3X + M[2,1] * e1_3X * e3_4Y + M[3,1] * e1_3X * e3_4Z + M[1,2] * e3_4X * e1_3Y + M[2,2] * e3_4Y * e1_3Y + M[3,2] * e1_3Y * e3_4Z + M[1,3] * e3_4X * e1_3Z + M[2,3] * e3_4Y * e1_3Z + M[3,3] * e3_4Z * e1_3Z
    b1 = M[1,1] * e1_3X * e2_3X + M[2,1] * e2_3X * e1_3Y + M[3,1] * e2_3X * e1_3Z + M[1,2] * e1_3X * e2_3Y + M[2,2] * e1_3Y * e2_3Y + M[3,2] * e2_3Y * e1_3Z + M[1,3] * e1_3X * e2_3Z + M[2,3] * e1_3Y * e2_3Z + M[3,3] * e1_3Z * e2_3Z
    b2 = M[1,1] * e2_3X * e2_3X + M[2,1] * e2_3X * e2_3Y + M[3,1] * e2_3X * e2_3Z + M[1,2] * e2_3X * e2_3Y + M[2,2] * e2_3Y * e2_3Y + M[3,2] * e2_3Y * e2_3Z + M[1,3] * e2_3X * e2_3Z + M[2,3] * e2_3Y * e2_3Z + M[3,3] * e2_3Z * e2_3Z
    b3 = M[1,1] * e3_4X * e2_3X + M[2,1] * e2_3X * e3_4Y + M[3,1] * e2_3X * e3_4Z + M[1,2] * e3_4X * e2_3Y + M[2,2] * e3_4Y * e2_3Y + M[3,2] * e2_3Y * e3_4Z + M[1,3] * e3_4X * e2_3Z + M[2,3] * e3_4Y * e2_3Z + M[3,3] * e3_4Z * e2_3Z
    c1 = M[1,1] * e1_3X * e3_4X + M[2,1] * e3_4X * e1_3Y + M[3,1] * e3_4X * e1_3Z + M[1,2] * e1_3X * e3_4Y + M[2,2] * e1_3Y * e3_4Y + M[3,2] * e3_4Y * e1_3Z + M[1,3] * e1_3X * e3_4Z + M[2,3] * e1_3Y * e3_4Z + M[3,3] * e1_3Z * e3_4Z
    c2 = M[1,1] * e2_3X * e3_4X + M[2,1] * e3_4X * e2_3Y + M[3,1] * e3_4X * e2_3Z + M[1,2] * e2_3X * e3_4Y + M[2,2] * e2_3Y * e3_4Y + M[3,2] * e3_4Y * e2_3Z + M[1,3] * e2_3X * e3_4Z + M[2,3] * e2_3Y * e3_4Z + M[3,3] * e2_3Z * e3_4Z
    c3 = M[1,1] * e3_4X * e3_4X + M[2,1] * e3_4X * e3_4Y + M[3,1] * e3_4X * e3_4Z + M[1,2] * e3_4X * e3_4Y + M[2,2] * e3_4Y * e3_4Y + M[3,2] * e3_4Y * e3_4Z + M[1,3] * e3_4X * e3_4Z + M[2,3] * e3_4Y * e3_4Z + M[3,3] * e3_4Z * e3_4Z

    
    zwischenschritt = (a1 - ((a1^2)/((phi_j-Φₚ)^2))) + ((((phi_k-Φₚ)*b1*a2 - (phi_j-Φₚ)*a1*a2)+((phi_k-Φₚ)*(b1^2) - (phi_j-Φₚ)*a1*b1))/((phi_j-Φₚ)*a2 - (phi_k-Φₚ)*b2)) - (((phi_k-Φₚ)*b1*2*a1*a2 - (phi_j-Φₚ)*a1*2*a1*a2)/(((phi_j-Φₚ)^2) * ((phi_j-Φₚ)*a2 - (phi_k-Φₚ)*b2))) + ((((phi_k-Φₚ)*b1 - (phi_j-Φₚ)*a1)^2)*(b2 - ((a2^2)/(phi_j-Φₚ)^2))/(((phi_j-Φₚ)*a2 - (phi_k-Φₚ)*b2)^2))
    p = ((((phi_k-Φₚ)*b3*a2 - (phi_j-Φₚ)*a3*a2 + (phi_k-Φₚ)*b3*b1 - (phi_j-Φₚ)*a3*b1)/((phi_j-Φₚ)*a2 - (phi_k-Φₚ)*b2)) - (((phi_k-Φₚ)*b3*2*a1*a2)/(((phi_j-Φₚ)*a2 - (phi_k-Φₚ)*b2)*((phi_j-Φₚ)^2))) + (((phi_j-Φₚ)*a3*2*a1*a2)/(((phi_j-Φₚ)*a2 - (phi_k-Φₚ)*b2)*((phi_j-Φₚ)^2))) - ((2*a1*a3)/((phi_j-Φₚ)^2)) + c1 + a3 + ((((2*((phi_k-Φₚ)*b1 - (phi_j-Φₚ)*a1)*(phi_k-Φₚ)*b3) + (2*((phi_k-Φₚ)*b1 - (phi_j-Φₚ)*a1)*(-1*(phi_j-Φₚ)*a3)))*(b2 - ((a2^2)/(phi_j-Φₚ)^2)))/(((phi_j-Φₚ)*a2 - (phi_k-Φₚ)*b2)^2)) + (((((phi_k-Φₚ)*b1 - (phi_j-Φₚ)*a1)*b3) + (((phi_k-Φₚ)*b1 - (phi_j-Φₚ)*a1)*c2) + (((phi_k-Φₚ)*b1 - (phi_j-Φₚ)*a1)*(((-2*a2*a3)/((phi_j-Φₚ)^2)))))/((phi_j-Φₚ)*a2 - (phi_k-Φₚ)*b2)))/zwischenschritt
    q = ((((((phi_j-Φₚ)*a3)^2) + (((phi_k-Φₚ)*b3)^2) - ((phi_k-Φₚ)*(phi_j-Φₚ)*b3*a3*2))/((((phi_j-Φₚ)*a2 - (phi_k-Φₚ)*b2))^2))*(b2 - ((a2^2)/(phi_j-Φₚ)^2)) + (((((phi_k-Φₚ)*(b3^2)) - (phi_j-Φₚ)*a3*b3)+ (((phi_k-Φₚ)*b3*c2) - (phi_j-Φₚ)*a3*c2) + (((phi_k-Φₚ)*b3*((-2*a2*a3)/(phi_j-Φₚ)^2)) - ((phi_j-Φₚ)*a3*((-2*a2*a3)/(phi_j-Φₚ)^2))))/((phi_j-Φₚ)*a2 - (phi_k-Φₚ)*b2)) + c3 - (a3/((phi_j-Φₚ)^2)))/zwischenschritt
    
    if (((p/2)^2 - q) < 0.0)
        #lambda₁ 
        lambda₁₁ = -1
        lambda₁₂ = -1
        #lambda₂  
        lambda₂₁ = -1
        lambda₂₂ = -1
    else 
        #lambda₁ wird berechnet 
        lambda₁₁ = -(p/2) + sqrt(((p/2)^2) - q)
        lambda₁₂ = -(p/2) - sqrt(((p/2)^2) - q)
        #lambda₂ wird berechnet 
        lambda₂₁ = lambda₂(lambda₁₁,phi_j,phi_k,Φₚ,a1,a2,a3,b1,b2,b3)
        lambda₂₂ = lambda₂(lambda₁₂,phi_j,phi_k,Φₚ,a1,a2,a3,b1,b2,b3)
    end 
    re1 = gh1(lambda₁₁,lambda₂₁,phi_j,phi_k,Φₚ,a1,a2,a3,b1,b2,b3,c1,c2,c3)
    re2 = gh1(lambda₁₂,lambda₂₂,phi_j,phi_k,Φₚ,a1,a2,a3,b1,b2,b3,c1,c2,c3)
    #falls lambda nicht leer ist
    if lambda₁₁ > 0.0 && lambda₁₁ < 1.0 && lambda₂₁ > 0.0 && lambda₂₁ < 1.0
        rComp[idx,1] = re1
    elseif lambda₁₂ > 0.0 && lambda₁₂ < 1.0 && lambda₂₂ > 0.0 && lambda₂₂ < 1.0
        rComp[idx,2] = re2        
    end 

    #localSolver2D_1 anwenden auf die drei faces
    localSolver2D_3(targetNode,otherNode1,otherNode2,otherNodeX1_2,otherNodeY1_2,otherNodeZ1_2,otherNodeX1_target,otherNodeY1_target,otherNodeZ1_target,otherNodeX2_target,otherNodeY2_target,otherNodeZ2_target,M,VALout,VALin,rComp,idx,3,4) #face 1,2,4, vertex 1 und vertex 2 Zeiten 
        
    localSolver2D_3(targetNode,otherNode1,otherNode3,otherNodeX3_1,otherNodeY3_1,otherNodeZ3_1,otherNodeX1_target,otherNodeY1_target,otherNodeZ1_target,otherNodeX3_target,otherNodeY3_target,otherNodeZ3_target,M,VALout,VALin,rComp,idx,5,6) #face 1,3,4, vertex 1 und vertex 3 Zeiten 

    localSolver2D_3(targetNode,otherNode2,otherNode3,otherNodeX2_3,otherNodeY2_3,otherNodeZ2_3,otherNodeX2_target,otherNodeY2_target,otherNodeZ2_target,otherNodeX3_target,otherNodeY3_target,otherNodeZ3_target,M,VALout,VALin,rComp,idx,7,8) #face 2,3,4, vertex 2 und vertex 3 Zeiten 

    rComp[idx,9] = ghd(otherNode1, otherNodeX1_target,otherNodeY1_target,otherNodeZ1_target,M)
    rComp[idx,10] = ghd(otherNode2, otherNodeX2_target,otherNodeY2_target,otherNodeZ2_target,M)
    rComp[idx,11] = ghd(otherNode3, otherNodeX3_target,otherNodeY3_target,otherNodeZ3_target,M)

    if (rComp[idx,9] <  rComp[idx,10])
        resultLine1 = rComp[idx,9]
    else
        resultLine1 = rComp[idx,10]
    end 

    if (resultLine1 < rComp[idx,11])
        resultLine2 = resultLine1
    else
        resultLine2 = rComp[idx,11]
    end

    if (rComp[idx,3] < rComp[idx,4])
        result2D_1 = rComp[idx,3]
    else
        result2D_1 = rComp[idx,4]
    end
    if (rComp[idx,5] < rComp[idx,6])
        result2D_2 = rComp[idx,5]
    else
        result2D_2 = rComp[idx,6]
    end
    if (rComp[idx,7] < rComp[idx,8])
        result2D_3 = rComp[idx,7]
    else
        result2D_3 = rComp[idx,8]
    end

    if (result2D_1 < result2D_2)
        result2D_4 = result2D_1
    else
        result2D_4 = result2D_2
    end
    if (result2D_4 < result2D_3)
        result2D = result2D_4
    else
        result2D = result2D_3    
    end

    if (rComp[idx,1] < rComp[idx,2])
        result3D = rComp[idx,1]
    else
        result3D = rComp[idx,2]
    end 

    if (resultLine2 < result2D)
        resultEnd1 = resultLine2
    else
        resultEnd1 = result2D
    end
    if (resultEnd1 < result3D)
        resultEnd2 = resultEnd1
    else
        resultEnd2 = result3D
    end
      
    
    if VALin[idx] > resultEnd2
        VALout[idx] = resultEnd2
    else
        VALout[idx] = VALin[idx] 
    end

    return nothing
end

function LocalSolverTet(x1_2,y1_2,z1_2,x1_3,y1_3,z1_3,x2_3,y2_3,z2_3,x1_4,y1_4,z1_4,x2_4,y2_4,z2_4,x3_4,y3_4,z3_4,v1,v2,v3,v4,tid1,M,active_patchArray,VALout,VALin,rComp)
    
    #x1_2,y1_2,z1_2,x1_3,y1_3,z1_3,x2_3,y2_3,z2_3,x1_4,y1_4,z1_4,x2_4,y2_4,z2_4,x3_4,y3_4,z3_4,v1,v2,v3,v4,tid,M,active_patchArray,VALout,VALin,rComp = x1_2,y1_2,z1_2,x1_3,y1_3,z1_3,x2_3,y2_3,z2_3,x1_4,y1_4,z1_4,x2_4,y2_4,z2_4,x3_4,y3_4,z3_4,v1,v2,v3,v4,tid,M,active_patchArray,VALout,VALin,rComp
    
    #i = 1
    #x1_2,y1_2,z1_2,x1_3,y1_3,z1_3,x2_3,y2_3,z2_3,x1_4,y1_4,z1_4,x2_4,y2_4,z2_4,x3_4,y3_4,z3_4
    idx = active_patchArray[tid1 + 1]*4-3
    localSolver3D_2(v1,v2,v3,v4,x2_3,y2_3,z2_3,x3_4,y3_4,z3_4,x2_4,y2_4,z2_4,x1_2,y1_2,z1_2,x1_3,y1_3,z1_3,x1_4,y1_4,z1_4,M,VALout,VALin,rComp,idx)
    #i = 2
    idx = active_patchArray[tid1 + 1]*4-3+1
    localSolver3D_2(v2,v1,v3,v4,x1_3,y1_3,z1_3,x3_4,y3_4,z3_4,x1_4,y1_4,z1_4,x1_2,y1_2,z1_2,x2_3,y2_3,z2_3,x2_4,y2_4,z2_4,M,VALout,VALin,rComp,idx)
    #i = 3
    idx = active_patchArray[tid1 + 1]*4-3+2
    localSolver3D_2(v3,v1,v2,v4,x1_2,y1_2,z1_2,x2_4,y2_4,z2_4,x1_4,y1_4,z1_4,x1_3,y1_3,z1_3,x2_3,y2_3,z2_3,x3_4,y3_4,z3_4,M,VALout,VALin,rComp,idx)
    #i = 4
    idx = active_patchArray[tid1 + 1]*4-3+3
    localSolver3D_2(v4,v1,v2,v3,x1_2,y1_2,z1_2,x2_3,y2_3,z2_3,x1_3,y1_3,z1_3,x1_4,y1_4,z1_4,x2_4,y2_4,z2_4,x3_4,y3_4,z3_4,M,VALout,VALin,rComp,idx)
    return nothing
end

#vorher Matrix 
# ab hier fangen die Funktionen für tetFIM-A_3D an 
function MainUpdate_Chunk_3D(VALin,VALout,GEO,N,threadsPerBlock,active_patchArray,NBH,cellCount,Cv,amountOfTetsinOnePatch,VALinCopy,soiV,soiVSum,rComp,i,blocksPerGrid, M)
    
    #VALin,VALout,GEO,N,threadsPerBlock,active_patchArray,NBH,cellCount,Cv,amountOfTetsinOnePatch,VALinCopy,soiV,soiVSum,rComp,i,blocksPerGrid, M = d_VALin,d_VALout,d_GEO,N,threadsPerBlock,d_active_patchArray,d_NBH,cellCount,d_Cv,amountOfTetsinOnePatch,d_VALinCopy,d_soiV,d_soiVSum,d_rComp,3,blocksPerGrid,cu(M)

    tid = (threadIdx().x - 1) + (blockIdx().x - 1) * blockDim().x
    bid = blockIdx().x
   
    # tid = 1498
    # bid = 1
    bid1 = floor(Int,(bid-1)/blocksPerGrid)+(1*i)
    #totalThreads = blockDim().x * gridDim().x
    #thread = threadIdx().x - 1 
    # if(tid >= length(active_patchArray))
    #     #@cuprintln("thread $tid, block $bid, totalThreads $totalThreads")
    #     return nothing 
    # end


    tid1 = tid+((i-1)*amountOfTetsinOnePatch) 
    if (tid1 + 1 > amountOfTetsinOnePatch*(i))
        #@cuprintln("thread $tid, block $bid, totalThreads $totalThreads")
        return nothing 
    end
    #@cuprintln("thread $tid, block $bid, totalThreads $totalThreads")
    if (active_patchArray[tid1+1] == 0)
        for j in 0:3
            Cv[floor(Int,(bid1-1)/blocksPerGrid)+1, (tid1%amountOfTetsinOnePatch)*4+1+j] = 1.0 
        end
        return nothing 
    else
        #Iterate 
        #while tid1 < N
            #e1_2 
            x1_2 = GEO[active_patchArray[tid1+1]*6-5,1]
            y1_2 = GEO[active_patchArray[tid1+1]*6-5,2]
            z1_2 = GEO[active_patchArray[tid1+1]*6-5,3]
            #e1_3
            x1_3 = GEO[active_patchArray[tid1+1]*6-5+1,1]
            y1_3 = GEO[active_patchArray[tid1+1]*6-5+1,2]
            z1_3 = GEO[active_patchArray[tid1+1]*6-5+1,3]
            #e2_3 
            x2_3 = GEO[active_patchArray[tid1+1]*6-5+2,1]
            y2_3 = GEO[active_patchArray[tid1+1]*6-5+2,2]
            z2_3 = GEO[active_patchArray[tid1+1]*6-5+2,3]
            #e1_4 
            x1_4 = GEO[active_patchArray[tid1+1]*6-5+3,1]
            y1_4 = GEO[active_patchArray[tid1+1]*6-5+3,2]
            z1_4 = GEO[active_patchArray[tid1+1]*6-5+3,3]
            #e2_4 
            x2_4 = GEO[active_patchArray[tid1+1]*6-5+4,1]
            y2_4 = GEO[active_patchArray[tid1+1]*6-5+4,2]
            z2_4 = GEO[active_patchArray[tid1+1]*6-5+4,3]
            #e3_4 
            x3_4 = GEO[active_patchArray[tid1+1]*6-5+5,1]
            y3_4 = GEO[active_patchArray[tid1+1]*6-5+5,2]
            z3_4 = GEO[active_patchArray[tid1+1]*6-5+5,3]
            
            v1 = VALin[active_patchArray[tid1 + 1]*4-3]
            v2 = VALin[active_patchArray[tid1 + 1]*4-3+1]
            v3 = VALin[active_patchArray[tid1 + 1]*4-3+2]
            v4 = VALin[active_patchArray[tid1 + 1]*4-3+3]
            LocalSolverTet(x1_2,y1_2,z1_2,x1_3,y1_3,z1_3,x2_3,y2_3,z2_3,x1_4,y1_4,z1_4,x2_4,y2_4,z2_4,x3_4,y3_4,z3_4,v1,v2,v3,v4,tid1,M,active_patchArray,VALout,VALin,rComp) 
            sync_threads()
            #reconcile-stage in t 
            #steht für die verschieden vettices im Dreieck 
            a = soiVSum[active_patchArray[tid1+1]]
            for j in 1:4
                idxx = (NBH[a+1]) #bei reconcile immer verändert den lese schritt 
                temp = VALout[idxx]
                for v in 1:soiV[(((active_patchArray[tid1+1])-1)*4)+j]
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
                VALout[active_patchArray[tid1 + 1]*4-3+(j-1)] = temp 

                a += soiV[(((active_patchArray[tid1+1])-1)*4)+j]
                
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

function MainUpdate2_Chunk_3D(VALin,VALout,GEO,N,threadsPerBlock,active_patchArray,NBH,cellCount,Cv,amountOfTetsinOnePatch,VALinCopy,soiV,soiVSum,i,blocksPerGrid)
    
    #VALin,VALout,GEO,N,threadsPerBlock,active_patchArray,NBH,cellCount,Cv,amountOfTetsinOnePatch,VALinCopy,soiV,soiVSum,i,blocksPerGrid = d_VALin,d_VALout,d_GEO,N,threadsPerBlock,d_active_patchArray,d_NBH,cellCount,d_Cv,amountOfTetsinOnePatch,d_VALinCopy,d_soiV,d_soiVSum,1,blocksPerGrid
    
    # Initialise some variables.
    tid = (threadIdx().x - 1) + (blockIdx().x - 1) * blockDim().x
    bid = blockIdx().x
    # tid = 0
    # bid = 1
    bid1 = floor(Int,(bid-1)/blocksPerGrid)+(1*i)
    totalThreads = blockDim().x * gridDim().x
    #thread = threadIdx().x - 1 
    tid1 = tid+((i-1)*amountOfTetsinOnePatch) 
    if (tid1 + 1 > amountOfTetsinOnePatch*(i))
        #@cuprintln("thread $tid, block $bid, totalThreads $totalThreads")
        return nothing 
    end
    if active_patchArray[tid1+1] == 0
        #@cuprintln("thread $tid, block $bid, totalThreads $totalThreads")
        return nothing 
    else
        for j in 0:3
            #update Cv(p)
            #|| ((VALin[active_patchArray[tid + 1]*3-2+i] != VALout[active_patchArray[tid + 1]*3-2+i]) && (VALout[active_patchArray[tid + 1]*3-2+i] != 1000.0))
            if ((VALout[active_patchArray[tid1 + 1]*4-3+j] > 0.0) && (VALout[active_patchArray[tid1 + 1]*4-3+j] < 1000.0)) || VALin[active_patchArray[tid1 + 1]*4-3+j] == 0.0 
                
                #swap Valin and VALout
                #VALin[active_patchArray[tid + 1 - totalThreads]*3-2+i] = 0.0
                VALinCopy[active_patchArray[tid1 + 1]*4-3+j] = VALout[active_patchArray[tid1 + 1]*4-3+j]
                if (VALin[active_patchArray[tid1 + 1]*4-3+j] == VALinCopy[active_patchArray[tid1 + 1]*4-3+j])
                    Cv[floor(Int,(bid1-1)/blocksPerGrid)+1, (((tid1)%amountOfTetsinOnePatch)*4)+1+j] = 1.0
                end
                #@cuprintln("thread $(tid + 1 - totalThreads), block $bid, VALin $(VALin[active_patchArray[tid + 1 - totalThreads]*3-2+i])")
                VALout[active_patchArray[tid1 + 1]*4-3+j] = VALout[active_patchArray[tid1 + 1]*4-3+j] - VALout[active_patchArray[tid1 + 1]*4-3+j]
            end
        end
        sync_threads()
        return nothing 
    end
end

function MainUpdate3_Chunk_3D(VALin,VALout,GEO,N,threadsPerBlock,active_patchArray,NBH,cellCount,Cv,amountOfTetsinOnePatch,VALinCopy,soiV,soiVSum,i,blocksPerGrid)
    tid2 = (threadIdx().x - 1) + (blockIdx().x - 1) * blockDim().x
    bid = blockIdx().x
    totalThreads = blockDim().x * gridDim().x
    #thread = threadIdx().x - 1 
    tid1 = tid2+((i-1)*amountOfTetsinOnePatch) 
    if (tid1 + 1 > amountOfTetsinOnePatch*(i))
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
            for j in 1:4
                idxx = NBH[a+1] 
                
                temp = VALinCopy[idxx]
                for v in 1:soiV[(((active_patchArray[tid1+1])-1)*4)+j]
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
                for h in 1:soiV[(((active_patchArray[tid1+1])-1)*4)+j]
                    #hier wird sich immer ein Vertex angeschaut von dem triangle 
                    idx = NBH[a+h]
                    if(idx != 0)
                        VALinCopy[idx] = temp 
                        #@cuprintln("thread $(tid2 + 1), block $bid, temp $( VALin[idx])")
                        #@cuprintln("index $idx, re $(VALout[idx])")
                    end
                end
                a += soiV[(((active_patchArray[tid1+1])-1)*4)+j]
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
            #d_active_patchArray_includes_Neighbour[(sizeActivePatchList*amountOfTetsinOnePatch + bid*amountOfTetsinOnePatch)+tid] = d_all_patches[d_ModifiedPatchOneRingArray[(d_active_patchList_indices[bid]-1) * amountOfNeighbourPatchesinOnePatch],tid]
        end 
        tid1 += totalThreads
    end 
    return nothing 
end

function addNeighbourToActivePatchArray_Chunk(active_patchArray_includes_Neighbour,all_patches,neighbourPatches_indices,sizeActivePatchList,amountOfTetsinOnePatch,neighbourPatches_indices_indices,additionalBlocks,threadsPerBlock_addNeighbourToActivePatchArray,i)
    #tid = threadIdx().x
    bid = blockIdx().x
    tid = (threadIdx().x - 1) + (blockIdx().x - 1) * blockDim().x
    tid1 = tid+((i-1)*amountOfTetsinOnePatch)
    bid1 = floor(Int,(bid-1)/additionalBlocks)+(1*i)
    totalThreads = blockDim().x * gridDim().x
    if (tid1+1 > (amountOfTetsinOnePatch*i))
        return nothing 
    end
    while tid < totalThreads
        j = neighbourPatches_indices_indices[bid1]
        active_patchArray_includes_Neighbour[1+(tid1%amountOfTetsinOnePatch)+((bid1-1)*amountOfTetsinOnePatch)+(amountOfTetsinOnePatch*sizeActivePatchList)] = all_patches[neighbourPatches_indices[j], (tid1%amountOfTetsinOnePatch)+1]
        
        tid += totalThreads
    end 
    return nothing
end


function CheckNeighbour_Chunk(VALin,GEO,NBH,Cv,C,cellCount,amountOfTetsinOnePatch,all_patches,PatchOneRing,sizeAllPatches,amountOfNeighbourPatchesinOnePatch,active_patchArray,sizeActivePatchList,active_patchArray_includes_Neighbour,VALinCopy,soiV,soiVSum,d_rComp,d_ModifiedPatchOneRingArray, CvH, d_active_patchList_indices, lengthPatchOneRing,M)

    #VALin,GEO,NBH,Cv,C,cellCount,amountOfTetsinOnePatch,all_patches,PatchOneRing,sizeAllPatches,amountOfNeighbourPatchesinOnePatch,active_patchArray,sizeActivePatchList,active_patchArray_includes_Neighbour,VALinCopy,soiV,soiVSum,d_rComp,d_ModifiedPatchOneRingArray, CvH, d_active_patchList_indices, lengthPatchOneRing,M = d_VALin,d_GEO,d_NBH,d_Cv,d_C,cellCount,amountOfTetsinOnePatch,d_all_patches,PatchOneRing,sizeAllPatches,amountOfNeighbourPatchesinOnePatch,d_active_patchArray,sizeActivePatchList,d_active_patchArray_includes_Neighbour,d_VALinCopy, d_soiV,d_soiVSum,d_rComp, d_ModifiedPatchOneRingArray,CvH, d_active_patchList_indices,lengthPatchOneRing,M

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
        @cuda threads=threadsPerBlock_reduce blocks=blocksPerGrid_reduce reduce_grid_atomic_Chunk(&,CvH,C,blocksPerGrid_reduce,amountOfTetsinOnePatch*4,i)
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
        
        if (amountOfTetsinOnePatch > 256 && ((ceil(Int,amountOfTetsinOnePatch/256))) <= 1024)  #hier die threadanzahl anpassen 
            threadsPerBlock_addNeighbourToActivePatchArray = 256
            blocksPerGrid_addNeighbourToActivePatchArray = (ceil(Int,amountOfTetsinOnePatch/256)) 
        elseif ((((ceil(Int,amountOfTetsinOnePatch/256))) > 1024) && (((ceil(Int,amountOfTetsinOnePatch/512))) <= 1024))
            threadsPerBlock_addNeighbourToActivePatchArray = 512
            blocksPerGrid_addNeighbourToActivePatchArray = (ceil(Int,amountOfTetsinOnePatch/512)) 
        elseif  ceil(Int,amountOfTetsinOnePatch/512) > 1024
            threadsPerBlock_addNeighbourToActivePatchArray = 1024
            blocksPerGrid_addNeighbourToActivePatchArray = ceil(Int,amountOfTetsinOnePatch/threadsPerBlock_addNeighbourToActivePatchArray)
        else
            threadsPerBlock_addNeighbourToActivePatchArray = amountOfTetsinOnePatch
            blocksPerGrid_addNeighbourToActivePatchArray = 1
        end 
    
        for i in 1:lengthOfNeighbourPatches_indices_indices
            @cuda threads=threadsPerBlock_addNeighbourToActivePatchArray blocks=blocksPerGrid_addNeighbourToActivePatchArray addNeighbourToActivePatchArray_Chunk(active_patchArray_includes_Neighbour,all_patches,neighbourPatches_indices_Check,sizeActivePatchList,amountOfTetsinOnePatch,neighbourPatches_indices_indices,blocksPerGrid_addNeighbourToActivePatchArray, threadsPerBlock_addNeighbourToActivePatchArray,i)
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
        @cuda blocks = blocksPerGrid_UpdateActivePatchList threads = threadsPerBlock_UpdateActivePatchList  UpdateActive_PatchList_indices_While(d_active_patchList_indices, active_patchArray_includes_Neighbour, all_patches, amountOfTetsinOnePatch, amountOfThreadsForUpdateActivePatchList,i)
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
    Cv1 = CUDA.zeros(Int,sizeActivePatchList,amountOfTetsinOnePatch*4)
    copyto!(Cv1,Cv)
    global d_Cv = cu(vcat(Cv1,CUDA.zeros(Int,lengthOfNeighbourPatches_indices_indices,amountOfTetsinOnePatch*4)))
        
    #C1 = zeros(Int,sizeActivePatchList)
    #copyto!(C1,C)
    #global d_C = cu(vcat(C1,zeros(Int,amountOfAddedNeighbours[1])))
    global d_C = CUDA.fill(1,sizeActivePatchList+lengthOfNeighbourPatches_indices_indices)


    if (amountOfTetsinOnePatch > 256 && ((ceil(Int,amountOfTetsinOnePatch/256))) <= 1024)  #hier die threadanzahl anpassen 
        threadsPerBlock = 256
        blocksPerGrid = (ceil(Int,amountOfTetsinOnePatch/256)) 
    elseif ((((ceil(Int,amountOfTetsinOnePatch/256))) > 1024) && (((ceil(Int,amountOfTetsinOnePatch/512))) <= 1024))
        threadsPerBlock = 512
        blocksPerGrid = (ceil(Int,amountOfTetsinOnePatch/512)) 
    elseif  ceil(Int,amountOfTetsinOnePatch/512) > 1024
        threadsPerBlock = 1024
        blocksPerGrid = ceil(Int,amountOfTetsinOnePatch/threadsPerBlock)
    else
        threadsPerBlock = amountOfTetsinOnePatch
        blocksPerGrid = 1
    end 

    N = threadsPerBlock * blocksPerGrid
    

    #do MainUpdate again with including neighbour patches 
    # @cuda blocks = blocksPerGrid threads = threadsPerBlock MainUpdate(VALin,VALout,GEO,N,threadsPerBlock,active_patchArray_includes_Neighbour,NBH,cellCount,d_Cv,amountOfTetsinOnePatch,Int(blocksPerGrid/size(d_Cv)[1]),VALinCopy)
    # synchronize()
    for i in 1:size(d_active_patchList_indices)[1]
        @cuda blocks = blocksPerGrid threads = threadsPerBlock MainUpdate_Chunk_3D(VALin,VALout,GEO,N,threadsPerBlock,active_patchArray_includes_Neighbour,NBH,cellCount,d_Cv,amountOfTetsinOnePatch,VALinCopy,soiV,soiVSum,d_rComp,i,blocksPerGrid,cu(M))
        synchronize()
    end 
    for i in 1:size(d_active_patchList_indices)[1]
        @cuda blocks = blocksPerGrid threads = threadsPerBlock MainUpdate2_Chunk_3D(VALin,VALout,GEO,N,threadsPerBlock,active_patchArray_includes_Neighbour,NBH,cellCount,d_Cv,amountOfTetsinOnePatch,VALinCopy,soiV,soiVSum,i,blocksPerGrid)
        synchronize()
    end 
    for i in 1:size(d_active_patchList_indices)[1]
        @cuda blocks = blocksPerGrid threads = threadsPerBlock MainUpdate3_Chunk_3D(VALin,VALout,GEO,N,threadsPerBlock,active_patchArray_includes_Neighbour,NBH,cellCount,d_Cv,amountOfTetsinOnePatch,VALinCopy,soiV,soiVSum,i,blocksPerGrid)
        synchronize()
    end 
    copyto!(VALin,VALinCopy)
    #Reduction 
    #@cuda threads=cld(length(d_Cv[1,:]),2) blocks=blocksPerGrid reduce_block(&,d_Cv,d_C, amountOfTetsinOnePatch*3)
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

    C2 = CUDA.zeros(Int,size(d_Cv)[1],amountOfTetsinOnePatch*4)
    copyto!(C2,d_Cv)
    # @cuda threads=threadsPerBlock blocks=blocksPerGrid reduce_grid_atomic(&,d_Cv,d_C,amountOfTetsinOnePatch*3)
    # @cuda threads=threadsPerBlock blocks=blocksPerGrid reduce_grid_atomic(&,cu(C2),d_C,Int(blocksPerGrid/size(C2)[1]),amountOfTetsinOnePatch*3)
    # synchronize()
   
    for i in 1:size(d_C)[1]
        @cuda threads=threadsPerBlock_reduce blocks=blocksPerGrid_reduce reduce_grid_atomic_Chunk(&,C2,d_C,blocksPerGrid_reduce,amountOfTetsinOnePatch*4,i)
        synchronize()
    end 
    return d_C, d_Cv, d_active_patchList_indices, d_ModifiedPatchOneRingArray, active_patchArray_includes_Neighbour
end

function UpdateActive_PatchArray_Chunk(NonConvergence_Indices,d_active_patchArray, d_active_patchArray_includes_Neighbour, amountOfTetsinOnePatch,i)
    # Initialise some variables.
    tid = (threadIdx().x - 1) + (blockIdx().x - 1) * blockDim().x
    totalThreads = blockDim().x * gridDim().x
    tid1 = tid+((i-1)*amountOfTetsinOnePatch) 
    if (tid1 + 1 > amountOfTetsinOnePatch*i)
        return nothing 
    end
    while tid < totalThreads
        idx = floor(Int, tid1/amountOfTetsinOnePatch)+1  
        #@cuprintln "idx $idx"
        d_active_patchArray[tid1+1] = d_active_patchArray_includes_Neighbour[((NonConvergence_Indices[idx]-1)*amountOfTetsinOnePatch)+(tid1%amountOfTetsinOnePatch)+1] 
        #@cuprintln "activePatchArray $(d_active_patchArray[(tid+1)])" 
        tid += totalThreads
    end
     
    return nothing
end

function UpdateActive_PatchList_indices_While(d_active_patchList_indices, d_active_patchArray, d_all_patches, amountOfTetsinOnePatch, amountOfThreadsForUpdateActivePatchList,i)
  
    tid = (threadIdx().x - 1) + (blockIdx().x - 1) * blockDim().x
    totalThreads = blockDim().x * gridDim().x
    
    if (tid + 1 > amountOfThreadsForUpdateActivePatchList)
        return nothing 
    end

    while tid < amountOfThreadsForUpdateActivePatchList
        if (d_active_patchArray[((i-1)*amountOfTetsinOnePatch)+1] == d_all_patches[(tid + 1),1])
            d_active_patchList_indices[i] = tid+1
        end 

        tid += totalThreads
    end 
   
    return nothing
end 


function UpdateActiveList_Chunk(d_all_patches,C,Cv,amountOfTetsinOnePatch,sizeActivePatchList, d_ModifiedPatchOneRingArray, active_patchArray_includes_Neighbour, sizeAllPatches, amountOfNeighbourPatchesinOnePatch,d_active_patchList_indices)
    
    #d_all_patches,C,Cv,amountOfTetsinOnePatch,sizeActivePatchList, d_ModifiedPatchOneRingArray, active_patchArray_includes_Neighbour, sizeAllPatches, amountOfNeighbourPatchesinOnePatch,d_active_patchList_indices = d_all_patches,d_C,d_Cv,amountOfTetsinOnePatch,length(d_active_patchList_indices), d_ModifiedPatchOneRingArray, d_active_patchArray_includes_Neighbour, sizeAllPatches, amountOfNeighbourPatchesinOnePatch, d_active_patchList_indices
    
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
        if (amountOfTetsinOnePatch > 256 && ((ceil(Int,amountOfTetsinOnePatch/256))) <= 1024)  #hier die threadanzahl anpassen 
            threadsPerBlock_addNeighbourToActivePatchArray = 256
            blocksPerGrid_addNeighbourToActivePatchArray = (ceil(Int,amountOfTetsinOnePatch/256)) 
        elseif ((((ceil(Int,amountOfTetsinOnePatch/256))) > 1024) && (((ceil(Int,amountOfTetsinOnePatch/512))) <= 1024))
            threadsPerBlock_addNeighbourToActivePatchArray = 512
            blocksPerGrid_addNeighbourToActivePatchArray = (ceil(Int,amountOfTetsinOnePatch/512)) 
        elseif  ceil(Int,amountOfTetsinOnePatch/512) > 1024
            threadsPerBlock_addNeighbourToActivePatchArray = 1024
            blocksPerGrid_addNeighbourToActivePatchArray = ceil(Int,amountOfTetsinOnePatch/threadsPerBlock_addNeighbourToActivePatchArray)
        else
            threadsPerBlock_addNeighbourToActivePatchArray = amountOfTetsinOnePatch
            blocksPerGrid_addNeighbourToActivePatchArray = 1
        end 
        
        #hier ist ein Fehler 
        for i in 1:lengthOfNeighbourPatches_indices_indices
            @cuda threads=threadsPerBlock_addNeighbourToActivePatchArray blocks=blocksPerGrid_addNeighbourToActivePatchArray addNeighbourToActivePatchArray_Chunk(active_patchArray_includes_Neighbour,d_all_patches,d_neighbourPatches_indices_Update,sizeActivePatchList,amountOfTetsinOnePatch,neighbourPatches_indices_indices,blocksPerGrid_addNeighbourToActivePatchArray, threadsPerBlock_addNeighbourToActivePatchArray,i)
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
    d_active_patchArray = CUDA.fill(0,(amountOfTetsinOnePatch*(sizeNonConvergence_Indices)))

    if (amountOfTetsinOnePatch > 256 && ((ceil(Int,amountOfTetsinOnePatch/256))) <= 1024)  #hier die threadanzahl anpassen 
        threadsPerBlock_updateA = 256
        blocksPerGrid_updateA = (ceil(Int,amountOfTetsinOnePatch/256)) 
    elseif ((((ceil(Int,amountOfTetsinOnePatch/256))) > 1024) && (((ceil(Int,amountOfTetsinOnePatch/512))) <= 1024))
        threadsPerBlock_updateA = 512
        blocksPerGrid_updateA = (ceil(Int,amountOfTetsinOnePatch/512)) 
    elseif  ceil(Int,amountOfTetsinOnePatch/512) > 1024
        threadsPerBlock_updateA = 1024
        blocksPerGrid_updateA = ceil(Int,amountOfTetsinOnePatch/threadsPerBlock_update)
    else
        threadsPerBlock_updateA = amountOfTetsinOnePatch
        blocksPerGrid_updateA = 1
    end 
    
    for i in 1:sizeNonConvergence_Indices
        @cuda blocks = blocksPerGrid_updateA threads = threadsPerBlock_updateA UpdateActive_PatchArray_Chunk(d_NonConvergence_Indices, d_active_patchArray, active_patchArray_includes_Neighbour, amountOfTetsinOnePatch,i)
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
        @cuda blocks = blocksPerGrid_UpdateActivePatchList threads = threadsPerBlock_UpdateActivePatchList  UpdateActive_PatchList_indices_While(d_active_patchList_indices, d_active_patchArray, d_all_patches, amountOfTetsinOnePatch, amountOfThreadsForUpdateActivePatchList,i)
        synchronize()
    end 
    
   
    return d_active_patchArray, d_active_patchList_indices
end

function tetFIM_A(lengthAllPatches, PatchOneRing, d_all_patches, d_active_patchList_indices, d_active_patchArray, d_active_patchArray_includes_Neighbour, 
    d_GEO, d_VALin, d_VALout, d_NBH, d_soiV, d_soiVSum, d_VALinCopy, cellCount, d_Cv, d_C, amountOfTetsinOnePatch, threadsPerBlock, blocksPerGrid, N, 
    sizeAllPatches, sizeActivePatchList, amountOfNeighbourPatchesinOnePatch, d_rComp, lengthPatchOneRing,d_ModifiedPatchOneRingArray,M)


    while true
      
        for i in 1:sizeActivePatchList
            #MainUpdate
            @cuda blocks = blocksPerGrid threads = threadsPerBlock MainUpdate_Chunk_3D(d_VALin,d_VALout,d_GEO,N,threadsPerBlock,d_active_patchArray,d_NBH,cellCount,d_Cv,amountOfTetsinOnePatch,d_VALinCopy,d_soiV,d_soiVSum,d_rComp,i,blocksPerGrid,cu(M))
            synchronize()
        end
     
        for i in 1:sizeActivePatchList
            @cuda blocks = blocksPerGrid threads = threadsPerBlock MainUpdate2_Chunk_3D(d_VALin,d_VALout,d_GEO,N,threadsPerBlock,d_active_patchArray,d_NBH,cellCount,d_Cv,amountOfTetsinOnePatch,d_VALinCopy,d_soiV,d_soiVSum,i,blocksPerGrid)
            synchronize()
        end 
        #CvH Hilfsvariable für die Reduktion 
        CvH = CUDA.zeros(Int,sizeActivePatchList,amountOfTetsinOnePatch*4)
        copyto!(CvH,d_Cv)

        for i in 1:sizeActivePatchList
            @cuda blocks = blocksPerGrid threads = threadsPerBlock MainUpdate3_Chunk_3D(d_VALin,d_VALout,d_GEO,N,threadsPerBlock,d_active_patchArray,d_NBH,cellCount,d_Cv,amountOfTetsinOnePatch,d_VALinCopy,d_soiV,d_soiVSum,i,blocksPerGrid)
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
    
        cN = CheckNeighbour_Chunk(d_VALin,d_GEO,d_NBH,d_Cv,d_C,cellCount,amountOfTetsinOnePatch,d_all_patches,PatchOneRing,sizeAllPatches,amountOfNeighbourPatchesinOnePatch,d_active_patchArray,sizeActivePatchList,d_active_patchArray_includes_Neighbour,d_VALinCopy, d_soiV,d_soiVSum,d_rComp, d_ModifiedPatchOneRingArray,CvH, d_active_patchList_indices,lengthPatchOneRing,M)
        
        d_C = cN[1]
        d_Cv = cN[2]
        d_active_patchList_indices = cN[3]
        d_ModifiedPatchOneRingArray = cN[4]
        d_active_patchArray_includes_Neighbour = cN[5]
        
        uA = UpdateActiveList_Chunk(d_all_patches,d_C,d_Cv,amountOfTetsinOnePatch,length(d_active_patchList_indices), d_ModifiedPatchOneRingArray, d_active_patchArray_includes_Neighbour, sizeAllPatches, amountOfNeighbourPatchesinOnePatch, d_active_patchList_indices) 
        if uA == 0
            break
        end
        d_active_patchArray = uA[1]
        d_active_patchList_indices = uA[2]
        
        sizeActivePatchList = Int(length(d_active_patchArray)/amountOfTetsinOnePatch)
        d_C = CUDA.fill(1,sizeActivePatchList)
        d_Cv = CUDA.fill(0,sizeActivePatchList,amountOfTetsinOnePatch*4)
    
        d_active_patchArray_includes_Neighbour = vcat(d_active_patchArray,CUDA.zeros(Int,(lengthAllPatches-length(d_active_patchArray))))
        d_VALout = CUDA.fill(1000.0f0, size(d_VALin)[1])
        #d_VALout = cu(VALout)

        #threads anzahl anpassen an anzahl der nodes maxthread anzahl 1024 per block 
        if (amountOfTetsinOnePatch > 256 && ((ceil(Int,amountOfTetsinOnePatch/256))) <= 1024)  #hier die threadanzahl anpassen 
            threadsPerBlock = 256
            blocksPerGrid = (ceil(Int,amountOfTetsinOnePatch/256)) 
        elseif ((((ceil(Int,amountOfTetsinOnePatch/256))) > 1024) && (((ceil(Int,amountOfTetsinOnePatch/512))) <= 1024))
            threadsPerBlock = 512
            blocksPerGrid = (ceil(Int,amountOfTetsinOnePatch/512)) 
        elseif  ceil(Int,amountOfTetsinOnePatch/512) > 1024
            threadsPerBlock = 1024
            blocksPerGrid = ceil(Int,amountOfTetsinOnePatch/threadsPerBlock)
        else
            threadsPerBlock = amountOfTetsinOnePatch
            blocksPerGrid = 1
        end 
        N = threadsPerBlock * blocksPerGrid
       
        d_rComp
        CvH
    end
    return d_VALin    
end 

#create vtk
function createVtk(VALin,grid,a,dh)
    hf = Array{Int64,1}()
    dictVAL = Dict{Int, Float32}()
    center = 0

    for i in  1:size(getcells(grid))[1]
        for j in 1:4
            center += 1
            if getcells(grid,i).nodes[j] ∉ hf
                push!(hf, getcells(grid,i).nodes[j])
                push!(dictVAL,getcells(grid,i).nodes[j] => VALin[center])
            end
        end 
    end
    k = size(getnodes(grid))[1]
    u = fill(0.0,a[2][1][k]+2)
    for i in 1:k
        u[a[2][1][i]] = dictVAL[i]
    end
    vtk_grid("my-solutionn", dh) do vtk
        vtk_point_data(vtk, dh, u)
    end
end 

function tetFIM_A_Benchmark(lengthAllPatches, PatchOneRing, d_all_patches, d_active_patchList_indicesCopy, d_active_patchArrayCopy, d_active_patchArray_includes_NeighbourCopy, 
    d_GEO, d_VAL_Array, VALout, d_NBH, d_soiV, d_soiVSum, d_VALinCopyCopy, cellCount, CHv, CH, amountOfTetsinOnePatch, threadsPerBlock, blocksPerGrid, N, 
    sizeAllPatches, sizeActivePatchList, amountOfNeighbourPatchesinOnePatch, rComp, lengthPatchOneRing,d_ModifiedPatchOneRingArrayCopy,M)


    d_active_patchList_indices = d_active_patchList_indicesCopy
    d_active_patchArray = d_active_patchArrayCopy
    d_active_patchArray_includes_Neighbour = d_active_patchArray_includes_NeighbourCopy
    d_ModifiedPatchOneRingArray = d_ModifiedPatchOneRingArrayCopy

    d_VALin = d_VAL_Array
    d_VALout = cu(VALout)
    d_VALinCopy = d_VALinCopyCopy
    d_Cv = CHv
    d_C = CH
    d_rComp = cu(rComp)

    CUDA.@profile begin 
        VALin = tetFIM_A(lengthAllPatches, PatchOneRing, d_all_patches, d_active_patchList_indices, d_active_patchArray, d_active_patchArray_includes_Neighbour, 
        d_GEO, d_VALin, d_VALout, d_NBH, d_soiV, d_soiVSum, d_VALinCopy, cellCount, d_Cv, d_C, amountOfTetsinOnePatch, threadsPerBlock, blocksPerGrid, N, 
        sizeAllPatches, sizeActivePatchList, amountOfNeighbourPatchesinOnePatch, d_rComp, lengthPatchOneRing,d_ModifiedPatchOneRingArray,M)
    end
    #return VALin
end

#Hauptausführungslogik 
function main()
    #Preprocessing
    
    #grid, hier festlegen wie fein das Gitter sein soll, je höher die Zahl desto feiner das Mesh 
    grid = generate_grid(Tetrahedron, (12, 12, 12));
    dh = DofHandler(grid)
    push!(dh, :u, 1, Lagrange{3, RefTetrahedron,1}())
    a = Ferrite.__close!(dh);

    # griderstelung scheint fehlerhaft zu sein, liegt an der Random Funktion bei fi 
    #unstructured grid
    # u_tri_grid = unstructured_triangle_grid(30,30,fi)
    # grid = u_tri_grid[1]
    # a = u_tri_grid[2]
    # dh = u_tri_grid[3]
    
    top = ExclusiveTopology(grid); #das hier braucht mega lange , hier eine schnellere variante finden 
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

    #speed function anisotropic and isotropic
    M = [1 0 0;
        0 1 0;
        0 0 1]
    
    #all vertices
    d_asd = CuArray{Node{3,Float64},1}(undef, size(getnodes(grid))[1])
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
    @cuda threads=threadsPerBlock blocks=blocksPerGrid gpu_initialization!_3D(d_asd,d_seedVertices,d_dictionary)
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
    #all_patches = do_coloring(colors,colorsM)
    #active_patchList = Int8.(createActive_PatchList(seedVertices,colors,colorsM))
    active_patchList = Int64.(createActive_PatchList(seedVertices,partions,partionsM,grid,sizeOnePartion1))
    active_patchList_indices = Int64.(createActive_PatchList_indices(seedVertices,partions,partionsM,grid,sizeOnePartion1))
    #Device variables activelist update scheme  
    d_all_patches = cu(all_patches)
    #d_active_patchList = cu(active_patchList)
    d_active_patchList_indicesCopy = cu(active_patchList_indices)
    active_patchArray = vec(reshape(permutedims(active_patchList),length(active_patchList),1))
    d_active_patchArrayCopy = cu(vec(reshape(permutedims(active_patchList),length(active_patchList),1)))
    active_patchArray_includes_Neighbour = vec(reshape(permutedims(active_patchList),length(active_patchList),1))
    for i in 1:(length(all_patches)-length(active_patchArray_includes_Neighbour))
        push!(active_patchArray_includes_Neighbour,0)
    end
    d_active_patchArray_includes_NeighbourCopy = cu(active_patchArray_includes_Neighbour)

    #Sizes of Device variables activelist
    amountOfTetsinOnePatch = length(all_patches[1,:])
    sizeAllPatches = Int(length(all_patches)/length(all_patches[1,:]))
    lengthAllPatches = length(all_patches)
    sizeActivePatchArray = length(active_patchArray)
    sizeActivePatchArrayIncludesNeighbour = length(active_patchArray_includes_Neighbour)
    sizeActivePatchList = size(active_patchList)[1]
    
  
    #One-Ring Datastructure 
    if (amountOfTetsinOnePatch > 256 && ((ceil(Int,amountOfTetsinOnePatch/256))) <= 1024)  #hier die threadanzahl anpassen 
        threadsPerBlock = 256
        blocksPerGrid = (ceil(Int,amountOfTetsinOnePatch/256)) 
        additionalBlocksPerPatch = (ceil(Int,amountOfTetsinOnePatch/256))
    elseif ((((ceil(Int,amountOfTetsinOnePatch/256))) > 1024) && (((ceil(Int,amountOfTetsinOnePatch/512))) <= 1024))
        threadsPerBlock = 512
        blocksPerGrid = (ceil(Int,amountOfTetsinOnePatch/512)) 
        additionalBlocksPerPatch = (ceil(Int,amountOfTetsinOnePatch/512))
    elseif  ceil(Int,amountOfTetsinOnePatch/512) > 1024
        threadsPerBlock = 1024
        blocksPerGrid = ceil(Int,amountOfTetsinOnePatch/threadsPerBlock)
        additionalBlocksPerPatch = ceil(Int,amountOfTetsinOnePatch/threadsPerBlock)
    else
        threadsPerBlock = amountOfTetsinOnePatch
        blocksPerGrid = 1
        additionalBlocksPerPatch = 1
    end 

    d_allTetsNodesFromPatch_Array = CUDA.zeros(Int, sizeAllPatches,amountOfTetsinOnePatch*4)

    #kann sein das hier ein Fehler ist 
    PatchOneRing = parallel_create_PatchOneRing_New_Chunk(blocksPerGrid, threadsPerBlock, d_all_patches, d_cells, d_allTetsNodesFromPatch_Array, amountOfTetsinOnePatch, sizeAllPatches, additionalBlocksPerPatch)
    d_ModifiedPatchOneRingArrayCopy = cu(vec(reshape((permutedims(PatchOneRing)),length(PatchOneRing),1))) 
    lengthPatchOneRing = length(PatchOneRing)
    amountOfNeighbourPatchesinOnePatch = length(PatchOneRing[1,:])

    #Matrix und Edgelength trennen, alle 6 edges speichern und dann schauen über vertices welches genommen werden kann bei mainupdate 
    #Cell-assembly data structure
    #GEO  
    GEO1 = zeros(Float64, size(getcells(grid))[1]*6, 3)
    d_GEO = cu(GEO1)
    amountOfThreadsForGEO =  Int(size(d_GEO)[1]/6)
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
    
    @cuda blocks = blocksPerGridGEO threads = threadsPerBlockGEO parallel_initializeGEO_While_3D(d_GEO,d_cells, d_nodesA,amountOfThreadsForGEO)
    synchronize() 
    #end 

    d_VAL_Array = CUDA.zeros(amountOfCells*4)
    amountOfThreadsForVAL = Int(size(d_VAL_Array)[1]/4)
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
    
    @cuda blocks = blocksPerGridVAL threads = threadsPerBlockVAL parallel_initializeVAL_While_3D(d_dictionary, d_cells, d_VAL_Array,amountOfThreadsForVAL)
    synchronize()
    
    VALout = fill(1000.0f0, size(d_VAL_Array)[1])
    NBH = initializeNBH_3D(grid,top)[1]
    soiV = initializeNBH_3D(grid,top)[2]

    
    d_VALinCopyCopy = CUDA.fill(0.0f0, size(VALout)[1])
    copyto!(d_VALinCopyCopy,cu(d_VAL_Array))
    cellCount = Int(((size(VALout)[1])/4))

    d_NBH = cu(NBH)
    d_soiV = cu(soiV)
    soiVSum = caluculateSoiVSum_3D(soiV,grid)
    d_soiVSum = cu(soiVSum)

    N = threadsPerBlock * blocksPerGrid

   
   
    CHv = CUDA.zeros(Int,sizeActivePatchList,amountOfTetsinOnePatch*4)
    CH = CUDA.fill(1,sizeActivePatchList)

    #zum Vergleich der beiden y-Werte aus den Nullstellen aus dem local solver
    # hier für 3D den wert anpassen. Hier kommt es eventuell so, dass 2+(2*3)+3
    # setzt sich zusammen aus: 2 - 3D Lösungen, (2*3) - zu jedem Triangle zwei Lösungen, 3 - über die drei edges zur Lösung  
    rComp = fill(1000.0, size(VALout)[1], 11) #man muss dieses vergleichsarray mehrdimensional machen wegen lese zugriffen und read zugriffen etc 
   
    

    # VALin = tetFIM_A(lengthAllPatches, PatchOneRing, d_all_patches, d_active_patchList_indices, d_active_patchArray, d_active_patchArray_includes_Neighbour, 
    # d_GEO, d_VALin, d_VALout, d_NBH, d_soiV, d_soiVSum, d_VALinCopy, cellCount, d_Cv, d_C, amountOfTetsinOnePatch, threadsPerBlock, blocksPerGrid, N, 
    # sizeAllPatches, sizeActivePatchList, amountOfNeighbourPatchesinOnePatch, d_rComp, lengthPatchOneRing,d_ModifiedPatchOneRingArray,M)

    VALin = tetFIM_A_Benchmark(lengthAllPatches, PatchOneRing, d_all_patches, d_active_patchList_indicesCopy, d_active_patchArrayCopy, d_active_patchArray_includes_NeighbourCopy, 
    d_GEO, d_VAL_Array, VALout, d_NBH, d_soiV, d_soiVSum, d_VALinCopyCopy, cellCount, CHv, CH, amountOfTetsinOnePatch, threadsPerBlock, blocksPerGrid, N, 
    sizeAllPatches, sizeActivePatchList, amountOfNeighbourPatchesinOnePatch, rComp, lengthPatchOneRing,d_ModifiedPatchOneRingArrayCopy,M)
    # #Output-Datei erstellen für das Mesh 
    # createVtk(VALin,grid,a,dh)

    # return findmax(d_VALin)
end 

#main()



# BenchmarkTools.DEFAULT_PARAMETERS.seconds = 200
#  t1 = @benchmark tetFIM_A_Benchmark(lengthAllPatches, PatchOneRing, d_all_patches, d_active_patchList_indicesCopy, d_active_patchArrayCopy, d_active_patchArray_includes_NeighbourCopy, 
#  d_GEO, d_VAL_Array, VALout, d_NBH, d_soiV, d_soiVSum, d_VALinCopyCopy, cellCount, CHv, CH, amountOfTetsinOnePatch, threadsPerBlock, blocksPerGrid, N, 
#  sizeAllPatches, sizeActivePatchList, amountOfNeighbourPatchesinOnePatch, rComp, lengthPatchOneRing,d_ModifiedPatchOneRingArrayCopy,M) samples = 20
#  popfirst!(t1.times)

# x1 = mean(t1).time/(10^6)



# #2
# x = 17.26/10^3

# #7
# y = 17.90

# #12
# z = 22.89



